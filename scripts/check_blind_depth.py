"""Check depth fallback and isolate the eight-frame verification constraints."""
import argparse
from dataclasses import replace

import numpy as np
import torch

from agent.replay_hrl import HOLD, PADDING, route_motions
from agent.short_planner import VECTORS
from agent.swept_collision import SweptCollision
from scripts.audit_blind_search import (
    OUT, RESULT, SLOTS, anchor_at, digest, inputs, policy, prepare, run, save, small_search, start,
)


def verify(env,padding,fixed):
    # Diagnostic only. Neither relaxed criterion is used in a replay.
    model = SweptCollision(replace(env.scene,player_radius=env.scene.player_radius+padding))
    commands = [(a,b) for a in env.full_ranking for b in range(len(VECTORS))]
    paths = []
    for a,b in commands:
        if fixed:
            first,tail = env.buffer.advance(a,HOLD,env.fixed_delay)
            second,_ = tail.advance(b,HOLD,env.fixed_delay)
            paths.append([first+second])
        else:
            paths.append(route_motions((a,b),env.belief))
    indices = np.cumsum([0]+[len(m) for m in paths[:-1]])
    moves = np.concatenate([np.asarray(p) for p in paths])
    points = env.position+env.scene.speed*VECTORS[moves].cumsum(axis=1)
    before = np.broadcast_to(env.position,(len(points),2))
    good = np.ones(len(points),dtype=bool)
    for offset,after in enumerate(points.transpose(1,0,2)):
        good &= model.edges(before,after,offset,1)[0]
        before = after
    valid = np.logical_and.reduceat(good,indices)
    return list(dict.fromkeys(a for (a,b),ok in zip(commands,valid,strict=True) if ok))


def soft(models,depth):
    class DepthFallback(policy(models,2,depth)):
        def _search_pair(self,top,details):
            choices,cost = super()._search_pair(top,details)
            if not choices:
                choices,extra = small_search(self.scene,self.belief,top,2,
                                             select_verified=lambda g:self._select(g,details))
                details['fallback'] = top
                cost += extra
            return choices,cost
    return DepthFallback


def evaluate(slot):
    ep,cases,worker,parent,models = inputs(slot)
    rows = []
    for case in cases:
        row = {k:case[k] for k in ('episode','start','delay')}
        if case['next_safe']['outcome']!='trace_end':
            env = start(ep,case,worker,parent,models,'base')
            if run(env)['actions']!=case['next_safe']['actions']:
                raise ValueError('Unmatched failure')
            row['probe'] = dict(robust=verify(env,PADDING,False),fixed=verify(env,PADDING,True),
                                raw=verify(env,0,False),raw_fixed=verify(env,0,True))
        for depth in (3,4):
            env = prepare(anchor_at(ep,worker,case),parent,None,case['delay'],env_class=soft(models,depth))
            row[f'soft{depth}'] = run(env)
        rows.append(row)
        print(slot,case['delay'],row['soft3']['end'],row['soft4']['end'],flush=True)
    save(OUT/f'search-depth-check-v2-{slot}.json',dict(reference=digest(RESULT),paths=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slot',type=int,choices=range(len(SLOTS)))
    torch.set_num_threads(1)
    evaluate(parser.parse_args().slot)
