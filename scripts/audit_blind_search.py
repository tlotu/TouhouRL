"""Audit frozen blind failures with wider fallback and longer lookahead."""
import argparse

import torch

from scripts.audit_budget_capture_ties import fingerprint
from scripts.audit_sequence_pilot_handoffs import prepare, selected
from scripts.blind_wait_stop import (
    CAPTURE, OUT, PLAN, RESULT, anchor_at, consume, digest, gate_class, load_blind, load_worker,
    read, save, weights,
)
from scripts.evaluate_replay_budget import small_search


CONFIG = dict(base=(2,2),four=(4,2),wide=(9,2),deep3=(2,3),deep4=(2,4))
SLOTS = [(e,s) for e in (1,2,3) for s in (0,340)]


def inputs(slot):
    ref,plan = read(RESULT),read(PLAN)
    parent,models = weights()
    if digest(PLAN)!=ref['plan'] or digest(CAPTURE)!=ref['capture'] or models!=plan['models']:
        raise ValueError('Blind references changed')
    number,start = SLOTS[slot]
    ep, = [e for e in load_blind(plan) if e.number==number]
    if ref['fingerprints'][number-1] != fingerprint(ep):
        raise ValueError('Episode mismatch')
    cases = [r for r in ref['paths'] if (r['episode'],r['start'])==(number,start)]
    return ep,cases,load_worker(),parent,models


def policy(models,width,depth):
    gate = gate_class(models['proposal'],'next_safe',models['student'],[])

    class Audit(gate):
        def _search_pair(self,top,details):
            # Fallback is disjoint so the original pair is never searched twice.
            def search(ranking):
                return small_search(self.scene,self.belief,ranking,depth,
                                    select_verified=lambda g:self._select(g,details))
            choices,checked = search(top)
            if not choices and width>2:
                more = self.full_ranking[2:width]
                if more:
                    choices,cost = search(more)
                    checked += cost
                    details['fallback'] = list(more)
            if len(top)>2 or checked>width*(1+9*(depth-1)):
                raise ValueError('Unexpected extension count')
            return choices,checked
    return Audit


def start(ep,case,worker,parent,models,arm):
    return prepare(anchor_at(ep,worker,case),parent,None,case['delay'],env_class=policy(models,*CONFIG[arm]))


def step(env):
    d = env.audit[-1]
    move = selected(env)
    if d.get('changed'):
        consume(env,{},env.stage+1)
        if env.stage==2:
            env.coef = None
    _,_,done,_,info = env.step(0)
    if move is not None and env.history[-1]['request']!=move:
        raise ValueError('Execution mismatch')
    return info['outcome'] if done else None


def coverage(env):
    rank = env.full_ranking
    verified = {}
    for depth in (1,2):
        valid = set()
        small_search(env.scene,env.belief,rank,depth,verified=valid)
        verified[depth] = [a for a in rank if a in valid]
    if set(rank[:2]).intersection(verified[2]) or not set(verified[2])<=set(verified[1]):
        raise ValueError('Invalid failure probe')
    return dict(frame=env.frame,position=env.position.tolist(),ranking=rank,shortlist=rank[:2],
                four_frames=verified[1],eight_frames=verified[2],
                first_valid_rank=rank.index(verified[2][0])+1 if verified[2] else None)


def run(env):
    actions,extra = [],[]
    while True:
        d = env.audit[-1]
        if 'fallback' in d:
            extra.append(dict(frame=env.frame,action=selected(env),tested=d['fallback']))
        if env.choices:
            actions.append([env.frame,selected(env)])
        outcome = step(env)
        if outcome:
            break
    return dict(end=env.frame,frames=env.frame-env.start,outcome=outcome,actions=actions,
                decisions=len(env.audit),edges=sum(d['checked'] for d in env.audit),
                peak=max(d['checked'] for d in env.audit),fallback=extra)


def compare(slot):
    ep,cases,worker,parent,models = inputs(slot)
    rows = []
    for case in cases:
        row = {k:case[k] for k in ('episode','start','delay')}
        ref = case['next_safe']
        for arm in CONFIG:
            env = start(ep,case,worker,parent,models,arm)
            result = row[arm] = run(env)
            if arm=='base':
                if any(result[k]!=ref[k] for k in ('actions','frames','outcome','end','decisions')):
                    raise ValueError('Baseline path changed')
                if result['outcome']=='no_verified_route':
                    row['stop'] = coverage(env)
                elif result['outcome']!='trace_end':
                    raise ValueError('Unexpected baseline termination')
            if arm in ('four','wide') and result['actions'][:len(ref['actions'])]!=ref['actions']:
                raise ValueError('Widening changed the original prefix')
            result['first_divergence'] = next((a[0] for a,b in zip(result['actions'],ref['actions']) if a!=b),None)
            if result['first_divergence'] is None and result['end']!=ref['end']:
                result['first_divergence'] = min(result['end'],ref['end'])
            print(slot,case['delay'],arm,result['end'],result['outcome'],flush=True)
        rows.append(row)
    save(OUT/f'search-width-depth-v2-{slot}.json',dict(reference=digest(RESULT),config=CONFIG,paths=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slot',type=int,choices=range(len(SLOTS)))
    torch.set_num_threads(1)
    compare(parser.parse_args().slot)
