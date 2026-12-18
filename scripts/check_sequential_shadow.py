"""Validate observed proposals and replay the new recording with fixed fallback limits."""
import json
from pathlib import Path

import numpy as np
import torch

from scripts.blind_wait_stop import (
    OUT, PLAN, RESULT, anchor_at, digest, fingerprint, load_capture, load_worker, prepare, read, save, weights,
)
from scripts.audit_blind_search import run
from scripts.live_budget_shadow import BudgetStudentShadow
from scripts.profile_sequential_search import compact, profiled
from scripts.report_sequential_search import cost, limited, outcomes
from scripts.sequential_shadow import frozen_shadow
from scripts.summarize_budget_shadow import summarize, timing_stats
from scripts.train_budget_motion_delta import augment


CAPTURE = Path('runs/laser-budget-sequential-shadow-002.jsonl')


def check():
    timing = summarize(CAPTURE)
    measured, events, outcomes = [], [], []
    with CAPTURE.open() as stream:
        header = json.loads(next(stream))
        ranker, fallback, config = frozen_shadow(header['model_sha256'])
        if any(header[k] != v for k,v in config.items()):
            raise ValueError('Shadow configuration differs')
        ctrl = BudgetStudentShadow(lambda obs:row['actor_logits'], lambda:frame, ranker=ranker,
                                   capture_started=lambda:(None,None), feature_transform=augment,
                                   fallback=fallback)
        for line in stream:
            row = json.loads(line)
            if row['event'] == 'episode_end':
                outcomes.append(row['reason'])
            if row['event'] != 'transition':
                ctrl.annotate(row)
                continue
            frame = row['info']['elapsed_frames']-row['info']['delta_frames']
            action = ctrl({k:np.asarray(v,np.float32) for k,v in row['observation'].items()})
            if action != row['action'] or action != row['committed_action']:
                raise ValueError('Baseline commitment mismatch')
            old = row['budget_shadow']
            replay = ctrl.annotate(row)['budget_shadow']
            if any(old[k] != v for k,v in replay.items() if not k.endswith('_ms')):
                raise ValueError('Observed proposal changed')
            if old['status'] != 'measured':
                continue
            if old['checked'] > 20 + 10*len(old['fallback']):
                raise ValueError('Excess search')
            if old['read_to_ready_ms'] is not None:
                measured.append(old)
            if old['fallback']:
                events.append(dict(episode=row['episode']+1,frame=frame,**old))
    if len(outcomes) != 3 or len(measured) != timing['timing']['search_ms']['n']:
        raise ValueError('Missing decisions')
    groups = {}
    for name,flag in [('normal',False),('fallback',True)]:
        samples = [r for r in measured if bool(r['fallback']) == flag]
        if samples:
            groups[name] = dict(timing=timing_stats(samples), peak_edges=max(r['checked'] for r in samples),
                                found=sum(r['proposed'] is not None for r in samples))
    return dict(timing=timing, groups=groups, outcomes=outcomes, events=events)


def compare(ep, case, worker, parent, models):
    row = dict(source=ep.source,episode=ep.number,**case)
    anchor = anchor_at(ep,worker,case)
    for name, chunk, cap in [('base',0,2), ('sequential',1,9), ('five',3,5)]:
        env = prepare(anchor,parent,None,case['delay'],env_class=profiled(models,chunk,cap))
        row[name] = dict(**run(env), samples=[compact(d) for d in env.audit])
        result = row[name]
        if result['outcome'] not in ('no_verified_route','trace_end') or result['peak'] > 10*cap:
            raise ValueError('Unexpected replay outcome')
    for name,cap in [('base',2),('five',5)]:
        r = row[name]
        if ((r['frames'], r['outcome']=='trace_end') != limited(row,cap) or
                r['actions'] != row['sequential']['actions'][:len(r['actions'])]):
            raise ValueError('Capped trajectory diverged')
    return row


def main():
    torch.set_num_threads(1)
    observed = check()
    print(observed['outcomes'], len(observed['events']),flush=True)
    save(OUT/'fallback-live-002.json',dict(capture=digest(CAPTURE),**observed))
    parent, models = weights()
    episodes = load_capture(CAPTURE,models['worker'],budget_student=models['parent'])
    seen = {h for ids in read(PLAN)['history'].values() for h in ids} | set(read(RESULT)['fingerprints'])
    ids = [fingerprint(e) for e in episodes]
    if len(set(ids)) != 3 or seen.intersection(ids):
        raise ValueError('Repeated episodes')
    worker, rows, skipped = load_worker(), [], []
    for ep in episodes:
        for start in (0,340):
            if start not in ep.priors:
                skipped.append([ep.number,start])
                continue
            for delay in (0,1):
                row = compare(ep,dict(start=start,delay=delay),worker,parent,models)
                rows.append(row)
                print(ep.number,start,delay,[row[k]['end'] for k in ('base','sequential','five')],flush=True)
    costs = {}
    for k in ('base','sequential','five'):
        samples = [s for r in rows for s in r[k]['samples']]
        costs[k] = dict(all=cost(samples),fallback=cost([s for s in samples if 'fallback' in s]))
    save(OUT/'fallback-replay-002.json',dict(capture=digest(CAPTURE), plan=digest(PLAN), fingerprints=ids,
         skipped=skipped, totals={w:outcomes(rows,w) for w in (2,5,9)}, costs=costs, paths=rows))


if __name__ == '__main__':
    main()
