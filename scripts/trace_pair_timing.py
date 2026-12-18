"""Verify archived joint failures and selected hindsight paths without suffix reuse."""
import argparse

import numpy as np
import torch

from scripts.audit_pair_timing import ARCHIVE, FROZEN, OUT, path_key
from scripts.audit_sequence_pilot_handoffs import prepare, selected
from scripts.balance_pair_supervision import GROUPS, replay_episodes
from scripts.collect_pair_context import ContextOrder
from scripts.distill_pair_heads import predict
from scripts.label_context_changes import endpoint
from scripts.label_fixed_pair_delays import anchor_at, digest, load_nets, load_worker, read, save
from scripts.label_gap_candidates import check


def joint(r):
    return (r['parent']['outcome']=='trace_end' and
            all(r[k]['outcome']!='trace_end' for k in ('heads','reject')))


def trace(ep,case,worker,parent,model,changes):
    pending = {c['frame']:c for c in changes}
    if len(changes)>2 or len(pending)!=len(changes):
        raise ValueError('Invalid schedule')

    class Scheduled(ContextOrder):
        def _select(self,geometry,details):
            action = super()._select(geometry,details)
            if self.frame not in pending:
                return action
            c = pending.pop(self.frame)
            if (set(geometry)!={0,3} or action!=c['original'] or action==c['action']
                    or c['action'] not in geometry or details['context']!=c['inputs']):
                raise ValueError('Proposal state differs')
            score = predict(model,np.array(c['inputs']),c['head'])
            np.testing.assert_allclose(score,c['scores'],rtol=0,atol=1e-10)
            return c['action']

    env = prepare(anchor_at(ep,worker,case),parent,None,case['delay'],env_class=Scheduled)
    seen = []
    while True:
        d = env.audit[-1]
        check(d)
        move = selected(env)
        seen.append(dict(frame=env.frame,position=env.position.tolist(),pair=d['shortlist'],checked=d['checked'],
                         geometry=d.get('geometry',{}),parent=d.get('proposed'),request=move))
        _,_,done,_,info = env.step(0)
        if move is not None and env.history[-1]['request']!=move:
            raise ValueError('Intervention did not execute')
        if done:
            break
    if pending:
        raise ValueError('Unreached decision')
    return dict(end=env.frame,outcome=info['outcome'],decisions=seen,changes=changes)


def failures(name):
    controls = {path_key(r):r for r in read(ARCHIVE)['paths'] if joint(r)}
    worker,parent = load_worker(),load_nets()['parent']
    plan = read(FROZEN)
    rows = []
    for ep,key,cases in replay_episodes(name,plan):
        for case in cases:
            r = controls.get((key,case['start'],case['delay']))
            if not r:
                continue
            row = {k:r[k] for k in ('source','episode','fingerprint','start','delay')}
            schedules = dict(stop=[],now=r['original'],first_only=r['original'][:1],
                             reject=r['audit']['reject']['changes'])
            for arm,schedule in schedules.items():
                row[arm] = trace(ep,case,worker,parent,plan['students']['heads'],schedule)
            for arm,ref in [('stop','parent'),('now','heads'),('reject','reject')]:
                if endpoint(row[arm])!=endpoint(r[ref]):
                    raise ValueError('Archived endpoint mismatch')
            parent_frames = {d['frame']:d for d in row['stop']['decisions']}
            for arm in ('now','reject','first_only'):
                changed = row[arm]['changes'][0]['frame']
                for d in row[arm]['decisions']:
                    if d['frame']>changed:
                        break
                    control = parent_frames[d['frame']]
                    if d['frame']<changed and d!=control:
                        raise ValueError('Different prefix')
                    if d['frame']==changed and (d['position']!=control['position'] or
                                               d['geometry']!=control['geometry'] or d['request']==control['request']):
                        raise ValueError('Invalid first divergence')
            print(name,ep.number,r['delay'],{k:row[k]['end'] for k in schedules},flush=True)
            rows.append(row)
    save(OUT/f'timing-failures-{name}.json',dict(archive=digest(ARCHIVE),paths=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=GROUPS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    failures(args.name)
