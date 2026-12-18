"""Enumerate one earlier verified hold, then resume the frozen policy."""
import argparse
from copy import copy

import torch

from scripts.audit_blind_search import OUT, RESULT, SLOTS, digest, inputs, read, save, selected, small_search, start, step
from scripts.audit_protected_departures import state_key


WINDOW = 64


def fork(root,action):
    env = copy(root)
    env.audit,env.history,env.edges,env.times = [root.audit[-1]],[],[],[]
    env.delayed_checks,env.forecasts = root.delayed_checks.copy(),root.forecasts.copy()
    env.choices,_ = small_search(root.scene,root.belief,[action],2)
    if selected(env)!=action:
        raise ValueError('Unverified alternative')
    return env


def follow(root,action,cache):
    env = fork(root,action)
    reason = step(env)
    path = []
    while not reason:
        d = env.audit[-1]
        key = (env.stage,env.skipped,env.coef is None,state_key(env),bool(d.get('changed')),tuple(d.get('context',())))
        if key in cache:
            result = cache[key]
            break
        if d['checked']>20 or len(d['shortlist'])>2:
            raise ValueError('Resume budget changed')
        path.append(key)
        reason = step(env)
    else:
        result = dict(end=env.frame,outcome=reason)
    for k in path:
        cache[k] = result
    return result


def inspect(ep,case,worker,parent,models,extended=False):
    ref = case['next_safe']
    end = ref['end']
    env = start(ep,case,worker,parent,models,'base')
    cache,probes = {},[]
    while True:
        remaining = end-env.frame
        d = env.audit[-1]
        original = selected(env)
        if (WINDOW<remaining<=2*WINDOW if extended else 0<=remaining<=WINDOW):
            if d.get('changed'):
                raise ValueError('Would override a learned correction')
            valid = set()
            small_search(env.scene,env.belief,env.full_ranking,2,verified=valid)
            if valid.intersection(d['shortlist'])!=set(d.get('geometry',{})):
                raise ValueError('Original verification differs')
            offers = []
            for rank,action in enumerate(env.full_ranking,1):
                if action in valid and action!=original:
                    outcome = follow(env,action,cache)
                    offers.append(dict(rank=rank,action=action,**outcome))
            probes.append(dict(frame=env.frame,lead=remaining,original=original,pair=d['shortlist'],offers=offers))
        reason = step(env)
        if reason:
            break
    if (reason!=ref['outcome'] or env.frame!=end or
            [[d['frame'],d['request']] for d in env.history]!=ref['actions']):
        raise ValueError('Original rollout differs')
    return dict(episode=ep.number,start=case['start'],delay=case['delay'],end=end,probes=probes)


def collect(slot,extended=False):
    ep,cases,worker,parent,models = inputs(slot)
    rows = []
    for case in cases:
        if case['next_safe']['outcome']=='trace_end':
            continue
        if extended:
            previous, = [r for r in read(OUT/f'search-early-{slot}.json')['paths'] if r['delay']==case['delay']]
            if any(t['outcome']=='trace_end' for d in previous['probes'] if d['lead'] for t in d['offers']):
                continue
        row = inspect(ep,case,worker,parent,models,extended)
        rows.append(row)
        print(slot,case['delay'],sum(len(d['offers']) for d in row['probes']),flush=True)
    name = 'extended' if extended else 'early'
    save(OUT/f'search-{name}-{slot}.json',dict(reference=digest(RESULT),window=WINDOW,paths=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slot',type=int,choices=range(len(SLOTS)))
    parser.add_argument('--extended',action='store_true')
    torch.set_num_threads(1)
    args = parser.parse_args()
    collect(args.slot,args.extended)
