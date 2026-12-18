"""Label single preventive actions before a failed five-candidate replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache

import numpy as np
import torch

from scripts.audit_blind_search import selected, step
from scripts.audit_protected_departures import state_key
from scripts.budget_fallback import search_ranked
from scripts.evaluate_replay_budget import small_search
from scripts.profile_sequential_search import (
    MODEL, OUT, PLAN, anchor_at, digest, fingerprint, load_worker, prepare, profiled,
    read, save, training, weights,
)


WINDOW = 24
BASELINE = OUT/'fallback-five-train-001.json'
ROOT = OUT/'early-route-001'
GROUPS = 14


def imminent(frame, end, outcome):
    return outcome == 'no_verified_route' and 0 < end-frame <= WINDOW


def reorder(ranking, action):
    top = ranking[:5]
    if action not in top:
        raise ValueError('Outside the original five')
    if action in top[:2]:
        return top
    return [top[0], action, *[a for a in top[1:] if a != action]]


def intervene(env, action, details):
    ranking = reorder(env.full_ranking, action)

    def choose(geometry):
        move = action if action in geometry else next(iter(geometry))
        details.update(geometry=geometry, proposed=move)
        return move

    details.update(intervention=action, tested_pair=ranking[:2])
    return search_ranked(env.scene, env.belief, ranking, choose, details, 3)


def check(d):
    pair = d.get('tested_pair',d['shortlist'])
    extra = d.get('fallback',[])
    if (not 1<=len(pair)<=2 or len(extra)>3 or len(set(pair+extra))!=len(pair)+len(extra)
            or not 0<d['pair_edges']<=10*len(pair)
            or not 0<=d['checked']-d['pair_edges']<=10*len(extra)):
        raise ValueError('Exceeded original budget')


def teacher(models):
    class Teacher(profiled(models,3,5)):
        def _search_pair(self, top, details):
            self.before = self.skipped, self.coef
            return super()._search_pair(top,details)
    return Teacher


def alternative(root, action, cache):
    env = copy(root)
    env.skipped, env.coef = root.before
    d = dict(frame=root.frame,shortlist=root.full_ranking[:2])
    env.audit, env.history, env.edges, env.times = [d], [], [], []
    env.forecasts,env.delayed_checks = root.forecasts.copy(),root.delayed_checks.copy()
    env.choices,d['checked'] = intervene(env,action,d)
    check(d)
    if selected(env)!=action:
        raise ValueError('Unverified alternative')
    reason = step(env)
    keys = []
    while not reason:
        item = env.audit[-1]
        check(item)
        # The cache is local to a single recording and frozen policy.
        key = (env.fixed_delay,env.stage,env.skipped,env.coef is None,state_key(env),
               bool(item.get('changed')),tuple(item.get('geometry',{}).items()))
        if key in cache:
            result = cache[key]
            break
        keys.append(key)
        reason = step(env)
    else:
        result = dict(end=env.frame,outcome=reason)
    for key in keys:
        cache[key] = result
    return result


def collect(ep, case, models, worker, parent, ref, cache, features):
    env = prepare(anchor_at(ep,worker,case),parent,None,case['delay'],env_class=teacher(models))
    visits = []
    while True:
        d = env.audit[-1]
        check(d)
        move = selected(env)
        if move is not None:
            rank = env.full_ranking[:5]
            hit = imminent(env.frame,ref['end'],ref['outcome'])
            row = dict(frame=env.frame, index=len(features), ranking=rank, original=move,
                       imminent=hit, offers=[])
            features.append(env.student_input)
            if hit:
                valid = set()
                small_search(env.scene,env.belief,rank,2,verified=valid)
                if move not in valid:
                    raise ValueError('Original choice failed independent probe')
                for i,a in enumerate(rank):
                    if a in valid and a!=move:
                        result = alternative(env,a,cache)
                        row['offers'].append(dict(action=a,rank=i+1,**result))
            visits.append(row)
        reason = step(env)
        if reason:
            break
    if (reason!=ref['outcome'] or env.frame!=ref['end'] or
            [[v['frame'],v['original']] for v in visits]!=ref['actions'] or
            [d['checked'] for d in env.audit]!=[d['checked'] for d in ref['samples']]):
        raise ValueError('Frozen five-action reference differs')
    return dict(start=case['start'],delay=case['delay'],end=env.frame,outcome=reason,visits=visits)


@lru_cache(maxsize=1)
def setup():
    torch.set_num_threads(1)
    parent,models = weights()
    if models!=read(PLAN)['models']:
        raise ValueError('Weights changed')
    return load_worker(),parent,models


def archives():
    cases = read(OUT/'fallback-train-001.json')['paths']
    earlier = read(BASELINE)
    if earlier['reference']!=digest(OUT/'fallback-train-001.json'):
        raise ValueError('Changed baseline')
    return {(r['source'],r['episode'],r['start'],r['delay']):p
            for r,p in zip(cases,earlier['paths'],strict=True)}


def groups():
    keys = list(dict.fromkeys(r['fingerprint'] for r in read(MODEL)['checks']))
    if len(keys)!=GROUPS:
        raise ValueError('Unexpected training set')
    return keys


def shard(idx):
    path = ROOT/f'labels-{idx}.json'
    group = groups()[idx]
    if path.exists():
        ref = read(path)
        if (ref['group']!=group or ref['baseline']!=digest(BASELINE) or
                ref['features']!=digest(ROOT/f'features-{idx}.npz') or ref['window']!=WINDOW):
            raise ValueError('Stale labels')
        return
    worker,parent,_ = setup()
    refs,cache,rows,x = archives(),{},[],[]
    for ep,c,nets,_ in training({group}):
        ref = refs[ep.source,ep.number,c['start'],c['delay']]
        rows.append(collect(ep,c,nets,worker,parent,ref,cache,x))
        print(idx,c['start'],c['delay'],sum(len(v['offers']) for v in rows[-1]['visits']),flush=True)
    if len(rows)!=4 or fingerprint(ep)!=group:
        raise ValueError('Missing episode')
    features = ROOT/f'features-{idx}.npz'
    with features.open('xb') as stream:
        np.savez_compressed(stream,x=np.stack(x))
    save(path,dict(group=group,source=ep.source,episode=ep.number,window=WINDOW,baseline=digest(BASELINE),
                   features=digest(features),paths=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=6)
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(shard,range(GROUPS)))
