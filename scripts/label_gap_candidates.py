"""Label clearance-stratified verified pairs under two post-rejection policies."""
import argparse
from collections import Counter
from copy import copy

import numpy as np
import torch

from scripts.audit_departure_handoffs import start_forced_hold
from scripts.audit_departure_stop_recovery import stop_state
from scripts.audit_protected_departures import state_key
from scripts.audit_sequence_pilot_handoffs import advance, prepare, selected
from scripts.balance_pair_supervision import SOURCES, TRAIN, replay_episodes
from scripts.check_fixed_pair_labels import fit_fold
from scripts.collect_pair_context import ContextOrder
from scripts.distill_context_changes import preference
from scripts.distill_pair_heads import CONFIG, FROZEN, TARGETS, predict, selector
from scripts.distill_right_guard import PLAN, features
from scripts.label_context_changes import BASE, endpoint, identity
from scripts.label_first_right import fold
from scripts.label_fixed_pair_delays import OUT, anchor_at, digest, load_nets, load_worker, read, save


PARTS = 4
RULES = ('retry','handoff')


def bin_name(gap):
    return 'negative' if gap < 0 else 'positive' if gap > 0 else 'equal'


def continuation_class(model, checks, key):
    groups = np.array([r['group'] for r in checks])
    test = groups == key
    x = np.array([r['x'] for r in checks])
    coef,bias = fit_fold(x, np.sign([r['gains'] for r in checks]), groups, test)
    for i in np.flatnonzero(test):
        np.testing.assert_allclose(x[i] @ coef+bias, checks[i]['prediction'], atol=1e-10, rtol=0)

    class Retry(selector(model)):
        def _select(self, geometry, details):
            action = super()._select(geometry, details)
            if self.stage==0 and action==3 and details.get('changed'):
                values = features(details['scores'],details['context']) @ coef + bias
                if min(values)<=0:
                    details.update(changed=False, proposed=0)
                    return 0
            return action

    return Retry


def check(d):
    if len(d['shortlist'])>2 or d['checked']>20:
        raise ValueError('Search budget exceeded')


def rollout(root, cls, action, delay, stage, cache):
    env = start_forced_hold(root,action,delay)
    env.__class__ = cls
    env.stage = stage
    env.coef,env.intercept = env.heads[stage]
    outcome = advance(env,action)
    path, changes = [], []
    while not outcome:
        d = env.audit[-1]
        check(d)
        # From here only the selected move, temporal state and remaining head affect the suffix.
        key = (delay,env.stage,state_key(env),bool(d.get('changed')))
        if key in cache:
            suffix = cache[key]
            changes.extend(suffix['changes'])
            end = endpoint(suffix)
            break
        path.append((key,len(changes)))
        if d.get('changed'):
            if env.stage>=2 or selected(env)!=d['proposed']:
                raise ValueError('Invalid correction')
            changes.append(dict(frame=env.frame,head=env.stage,action=selected(env)))
            env.stage += 1
            if env.stage==2:
                env.coef = None
            else:
                env.coef,env.intercept = env.heads[1]
        _,_,done,_,info = env.step(0)
        if d.get('changed') and env.history[-1]['request']!=d['proposed']:
            raise ValueError('Missing correction')
        if done:
            outcome = info['outcome']
    else:
        end = dict(end=env.frame,outcome=outcome)
    if [c['head'] for c in changes]!=list(range(stage,stage+len(changes))) or len(changes)>2-stage:
        raise ValueError('Incorrect correction budget')
    for key,index in path:
        cache[key] = dict(**end,changes=changes[index:])
    return dict(**end,changes=changes)


def sample(pool, prior):
    wanted = list(prior)
    if not prior.keys() <= pool.keys():
        raise ValueError('Missing archived trigger')
    # Keep both extremes in each signed stratum and spread ties across time.
    for bucket in ('negative','equal','positive'):
        keys = [k for k,r in pool.items() if k not in prior and r['bucket']==bucket]
        keys.sort(key=lambda k:(pool[k]['x'][3],pool[k]['frame'],k))
        if keys:
            wanted.append(keys[0])
            if len(keys)>1:
                wanted.append(keys[-1])
    return wanted


def collect(ep,key,cases,old,guard,plan,worker,parent):
    model = fold(plan,key)
    cls = continuation_class(model,guard['checks'],key)
    prior = {identity(r,r['inputs']):r for r in old['roots']}
    pool, cache = {}, {}
    for case in cases:
        env = prepare(anchor_at(ep,worker,case),parent,None,case['delay'],env_class=ContextOrder)
        while True:
            d = env.audit[-1]
            check(d)
            if 'context' in d and selected(env)==0:
                state = dict(frame=env.frame,position=env.position.tolist(),**stop_state(env))
                ident = identity(state,d['context'])
                if ident not in pool:
                    scores = predict(model,np.array(d['context']),0)
                    x = features(scores,d['context']).tolist()
                    snap = copy(env)
                    snap.audit, snap.history = [d], []
                    pool[ident] = dict(**state,inputs=d['context'],x=x,bucket=bin_name(x[3]),
                                       original=ident in prior,visits=[],snap=snap)
                pool[ident]['visits'].append(dict(start=case['start'],delay=case['delay']))
            _,_,done,_,info = env.step(0)
            if done:
                break
        if endpoint(case['parent'])!=dict(end=env.frame,outcome=info['outcome']):
            raise ValueError('Parent trajectory differs')
    wanted = sample(pool,prior)
    print(ep.number,'pool',Counter(r['bucket'] for r in pool.values()),'selected',len(wanted),flush=True)
    rows = []
    for ident in wanted:
        r = pool[ident]
        root = r.pop('snap')
        trials = []
        for delay in (0,1):
            trial = dict(right=rollout(root,cls,3,delay,1,cache),
                         handoff=rollout(root,cls,0,delay,1,cache),
                         retry=rollout(root,cls,0,delay,0,cache))
            if ident in prior:
                ref = prior[ident]
                np.testing.assert_allclose(r['x'][:2],ref['scores'],atol=1e-10,rtol=0)
                for arm,old_arm in [('right','right'),('handoff','idle')]:
                    old_trial = ref['trials'][delay][old_arm]
                    if endpoint(trial[arm])!=old_trial['one']:
                        raise ValueError('Archived corrected endpoint differs')
                    c = old_trial['correction']
                    if trial[arm]['changes']!=([dict(head=1,frame=c['frame'],action=c['action'])] if c else []):
                        raise ValueError('Archived correction differs')
            trials.append(trial)
        gains = {rule:[t['right']['end']-t[rule]['end'] for t in trials] for rule in RULES}
        rows.append(dict(**r,trials=trials,gains=gains,labels={k:preference(v) for k,v in gains.items()}))
    return dict(episode=ep.number, group=key, paths=len(cases), pool=Counter(r['bucket'] for r in pool.values()), rows=rows)


def main(name,part):
    guard,plan = read(PLAN),read(FROZEN)
    plan['training'] = read(BASE)['training']
    if (guard['frozen']!=digest(FROZEN) or plan['targets']!=digest(TARGETS)
            or CONFIG!=plan['config'] or plan['training']!=digest(TRAIN)):
        raise ValueError('Training references changed')
    worker,parent = load_worker(),load_nets()['parent']
    for i,(ep,key,cases) in enumerate(replay_episodes(name,plan)):
        if i%PARTS!=part:
            continue
        archive = OUT/f'first-right-{name}-{i%2}.json'
        if guard['sources'][archive.name]!=digest(archive):
            raise ValueError('Original trigger data changed')
        path = OUT/f'gap-labels-{name}-{ep.number}.json'
        if path.exists() and read(path)['guard']==digest(PLAN):
            continue
        original = read(archive)['episodes'][key]
        result = collect(ep,key,cases,original,guard,plan,worker,parent)
        save(path,dict(guard=digest(PLAN),source=name,**result))
        print(name,ep.number,'saved',len(result['rows']),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',choices=SOURCES)
    parser.add_argument('part',type=int,choices=range(PARTS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args.source,args.part)
