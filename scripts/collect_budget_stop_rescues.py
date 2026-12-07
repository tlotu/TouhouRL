"""Collect and label first shortlist failures on episode-disjoint cached captures."""
import argparse
import json
from pathlib import Path

import torch

from agent.replay_hrl import ReplayWorker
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
    runs = Path('runs')
    reference = runs/'hrl-young-escape-gate-cache-001.json'
    discovery = runs/'hrl-young-stop-options-001.json'
    ref = json.loads(reference.read_text())
    excluded = {(r['source'],r['episode']) for r in json.loads(discovery.read_text())['rows']}
    expected = {(c['source'],c['episode'],c['start'],c['delay']):c['runs']['baseline'] for c in ref['cases']}
    if digest(BASE) != ref['worker']:
        raise ValueError('Worker changed')
    torch.set_num_threads(1)
    parent = json.loads((PREVIOUS/'report.json').read_text())['pooled']
    model = load_student(PREVIOUS,parent['checkpoint'],ref['student'],parent['inputs'])
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE,device='cpu')
    worker = ReplayWorker(backend.action_logits,prune_failed=True)
    rows, stops, splits = [], [], []
    seen, observed = {}, set()
    for source, checksum in ref['sources'].items():
        path = Path(source)
        if digest(path) != checksum:
            raise ValueError('Capture changed')
        episodes = load_capture(path,ref['worker'],cached_shadow=True)
        for i,ep in enumerate(episodes):
            if (source,ep.number) in excluded:
                raise AssertionError('Discovery episode included')
            split = 'validation' if ep.number in (3,6,9) else 'training'
            splits.append(dict(source=source,episode=ep.number,split=split))
            for start in (0,340):
                anchor = CoverageEnv(episodes,worker,verify=True)
                anchor.reset(seed=0,options=dict(episode=i,frame=start,delay=0))
                for delay in (0,1):
                    env = student_env(anchor,delay,model)
                    while True:
                        _,_,done,_,info = env.step(0)
                        if done:
                            break
                    key = source,ep.number,start,delay
                    baseline = expected[key]
                    if (env.frame,info['outcome']) != (baseline['end'],baseline['outcome']):
                        raise AssertionError('Baseline changed')
                    observed.add(key)
                    row = dict(source=source,episode=ep.number,start=start,delay=delay,split=split,
                               end=env.frame,outcome=info['outcome'])
                    rows.append(row)
                    if info['outcome'] != 'no_verified_route':
                        continue
                    state = inspect(env)
                    identity = (source,ep.number,env.frame,json.dumps([state[k] for k in ('position','queue','belief')]))
                    if identity not in seen:
                        trials = []
                        for action in state['verified']:
                            outcomes = [run_direction(env,action,d,ep.end-env.frame) for d in (0,1)]
                            if None in outcomes:
                                raise AssertionError('Verified rescue failed to start')
                            trials.append(dict(action=action,outcomes=outcomes))
                        seen[identity] = len(stops)
                        stops.append(dict(source=source,episode=ep.number,split=split,state=state,
                                          trace_end=ep.end,trials=trials))
                    row['stop_index'] = seen[identity]
            print(path.name,ep.number,len(stops),flush=True)
    if observed != set(expected):
        raise AssertionError('Incomplete cohort')
    with out.open('x') as stream:
        json.dump(dict(inputs={str(p):digest(p) for p in (reference,discovery)},sources=ref['sources'],
                       worker=ref['worker'],student=ref['student'],splits=splits,runs=rows,stops=stops),
                  stream,allow_nan=False)


if __name__=='__main__':
    main()
