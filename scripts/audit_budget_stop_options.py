"""Compare all verified eight-frame first actions along two frozen-student continuations."""
import argparse
from dataclasses import astuple
import json
from pathlib import Path

import torch

from agent.boundary_control import feasible_actions
from agent.replay_hrl import HOLD, ReplayWorker, rebase
from scripts.audit_budget_capture_ties import CAPTURES
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_continuation import student_env
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


def inspect(env):
    obs = rebase(env.episode.samples[env.frame].observation, env.position)
    allowed = feasible_actions(obs, HOLD)
    verified = set()
    small_search(env.scene, env.belief, allowed, 2, verified=verified)
    top = env.audit[-1]['shortlist']
    chosen = next((a for a in top if a in verified), None)
    actual = env.choices[0].route.actions[0] if env.choices else None
    if chosen != actual:
        raise AssertionError('Full audit disagrees with student verification')
    return dict(frame=env.frame,position=env.position.tolist(),queue=astuple(env.buffer),
                belief=sorted(astuple(q) for q in env.belief),allowed=list(allowed),top=top,
                verified=sorted(verified),chosen=chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    runs = Path('runs')
    cohort, votes, reference = [runs/f'hrl-young-{s}.json' for s in
                                ('refresh-teacher-002','teacher-votes-002','cross-zero-001')]
    read = lambda p: json.loads(p.read_text())
    selected = read(cohort)
    if digest(votes)!=selected['inputs'][str(votes)] or digest(reference)!=selected['inputs'][str(reference)]:
        raise ValueError('Input changed')
    labels = read(votes)['rows']
    ref = read(reference)
    if digest(BASE)!=ref['worker']:
        raise ValueError('Worker changed')
    parent = read(PREVIOUS/'report.json')['pooled']
    torch.set_num_threads(1)
    model = load_student(PREVIOUS,parent['checkpoint'],ref['student'],parent['inputs'])
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE,device='cpu')
    worker = ReplayWorker(backend.action_logits,prune_failed=True)
    episodes, rows = {}, []
    for case in selected['rows']:
        label, = [r for r in labels if all(r[k]==case[k] for k in ('source','episode','frame','top','gain_first'))]
        source = case['source']
        path = Path(source)
        if source not in episodes:
            if digest(path)!=ref['sources'][source]:
                raise ValueError('Capture changed')
            episodes[source] = load_capture(path,ref['worker'],include_legacy_shadows=path in CAPTURES)
        eps = episodes[source]
        i, = [i for i,ep in enumerate(eps) if ep.number==case['episode']]
        anchor = CoverageEnv(eps,worker,verify=True)
        start = case['frame']
        anchor.reset(seed=0,options=dict(episode=i,frame=start,delay=0))
        for delay in (0,1):
            stop = start+label['trials'][0][delay]['frames']
            traces = []
            for index,action in enumerate(case['top']):
                env = student_env(anchor,delay,model)
                if (env.position.tolist()!=label['position'] or list(astuple(env.buffer)[:2])!=label['queue'][:2]
                    or list(env.buffer.pending)!=label['queue'][2] or env.audit[-1]['shortlist']!=case['top']):
                    raise AssertionError('Root changed')
                trace = []
                while True:
                    if env.frame<=stop:
                        trace.append(inspect(env))
                    if env.frame==start:
                        env.choices,_ = small_search(env.scene,env.belief,[action],2)
                        if not env.choices:
                            raise AssertionError('Forced action unavailable')
                    _,_,done,_,info = env.step(0)
                    if done:
                        break
                expected = label['trials'][index][delay]
                if (env.frame-start,info['outcome'])!=(expected['frames'],expected['outcome']):
                    raise AssertionError('Archived continuation changed')
                traces.append(trace)
            if [z['frame'] for z in traces[0]]!=[z['frame'] for z in traces[1]] or traces[0][-1]['frame']!=stop:
                raise AssertionError('Unmatched decision frames')
            if traces[0][-1]['chosen'] is not None or traces[1][-1]['chosen'] is None:
                raise AssertionError('Unexpected stop')
            rows.append(dict(source=source,episode=case['episode'],root=start,top=case['top'],delay=delay,
                             stop=stop,ends=[p[delay] for p in label['trials']],traces=traces))
    with out.open('x') as stream:
        json.dump(dict(inputs={str(p):digest(p) for p in (cohort,votes,reference)},rows=rows),stream,allow_nan=False)


if __name__=='__main__':
    main()
