"""Force omitted verified directions once at distinct archived student stops."""
import argparse
import json
from pathlib import Path

import torch

from agent.replay_hrl import ReplayWorker
from scripts.audit_budget_capture_ties import CAPTURES
from scripts.audit_budget_extended_ties import run_direction
from scripts.audit_budget_stop_options import inspect
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.train_budget_continuation import student_env
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    stops = Path('runs/hrl-young-stop-options-001.json')
    reference = Path('runs/hrl-young-cross-zero-001.json')
    archive = json.loads(stops.read_text())
    ref = json.loads(reference.read_text())
    if digest(reference) != archive['inputs'][str(reference)] or digest(BASE) != ref['worker']:
        raise ValueError('Frozen inputs changed')
    parent = json.loads((PREVIOUS/'report.json').read_text())['pooled']
    torch.set_num_threads(1)
    model = load_student(PREVIOUS,parent['checkpoint'],ref['student'],parent['inputs'])
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE,device='cpu')
    worker = ReplayWorker(backend.action_logits,prune_failed=True)
    episodes, cases = {}, {}
    for row in archive['rows']:
        target = row['traces'][0][-1]
        if not target['verified']:
            continue
        source, number = row['source'], row['episode']
        key = (source,number,target['frame'],json.dumps([target[k] for k in ('position','queue','belief')]))
        origin = dict(frame=row['root'],delay=row['delay'])
        if key in cases:
            cases[key]['origins'].append(origin)
            continue
        path = Path(source)
        if source not in episodes:
            if digest(path) != ref['sources'][source]:
                raise ValueError('Capture changed')
            episodes[source] = load_capture(path,ref['worker'],include_legacy_shadows=path in CAPTURES)
        eps = episodes[source]
        i, = [i for i,ep in enumerate(eps) if ep.number==number]
        anchor = CoverageEnv(eps,worker,verify=True)
        anchor.reset(seed=0,options=dict(episode=i,frame=row['root'],delay=0))
        env = student_env(anchor,row['delay'],model)
        for expected in row['traces'][0][:-1]:
            if env.frame != expected['frame'] or env.choices[0].route.actions[0] != expected['chosen']:
                raise AssertionError('Prefix changed')
            if env.step(0)[2]:
                raise AssertionError('Premature stop')
        if json.loads(json.dumps(inspect(env))) != target or env.choices:
            raise AssertionError('Failed to reproduce stop')
        trials = []
        for action in target['verified']:
            outcomes = [run_direction(env,action,d,env.episode.end-env.frame) for d in (0,1)]
            if None in outcomes:
                raise AssertionError('Archived action no longer verified')
            trials.append(dict(action=action,outcomes=outcomes))
        cases[key] = dict(source=source,episode=number,stop=target,trace_end=env.episode.end,
                          origins=[origin],trials=trials)
    if len(cases)!=7 or sum(len(c['trials']) for c in cases.values())!=10:
        raise AssertionError('Incomplete cohort')
    with out.open('x') as stream:
        json.dump(dict(inputs={str(p):digest(p) for p in (stops,reference)},worker=ref['worker'],
                       student=ref['student'],cases=list(cases.values())),stream,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
