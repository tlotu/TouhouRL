"""Distill a decision at the second proposal from both causal observations."""
from collections import Counter

import numpy as np

from agent.short_planner import VECTORS
from scripts.collect_wait_changes import (
    CONFIG, MODEL, OUT, PRIOR, digest, groups, read, save, shard_path, signed,
)
from scripts.distill_early_gate import fit, score
from scripts.distill_preventive_wait import describe


FROZEN = OUT/'frozen.json'
MAIN = 'joint'
MODES = (MAIN,'current','original_joint','mixed')
PHASES = (0,4)


def features(first,nxt):
    span = nxt['frame']-first['frame']
    if span<=0 or span%4:
        raise ValueError('Expected a subsequent decision')
    left,right = np.asarray(first['inputs']),np.asarray(nxt['inputs'])
    a,b = first['action'],nxt['action']
    return np.concatenate((left,right,right-left,
                           [np.log1p(span/4),float(a==b),VECTORS[a]@VECTORS[b]],
                           VECTORS[b]-VECTORS[a]))


def decision(model,first,nxt,mode=MAIN):
    if nxt is None:
        return None
    x = nxt['inputs'] if mode=='current' else features(first,nxt)
    return score(model,x)


def include(s,mode):
    if mode=='original_joint':
        return not s['new']
    return mode=='mixed' or s['rejected']


def fit_head(states,mode):
    examples = []
    for s in states:
        if not include(s,mode):
            continue
        for t in s['trials']:
            if not signed(t):
                continue
            nxt = t['next']
            if nxt is None:
                raise ValueError('Non-tie without a second proposal')
            x = nxt['inputs'] if mode=='current' else features(s['first'],nxt)
            examples.append(dict(group=s['group'],inputs=x,trials=[t]))
    return fit(examples,'paired')


def describe_subset(states):
    counts = describe(states)
    harmful = [s for s in states if any(signed(t)<0 for t in s['trials'])]
    losses = [s for s in states if any(t['delta']<0 for t in s['trials'])]
    return dict(**counts,harmful_states=len(harmful),harmful_groups=len({s['group'] for s in harmful}),
                loss_states=len(losses),loss_groups=len({s['group'] for s in losses}))


def gather():
    prior = read(MODEL)
    states,files,counts = [],{},Counter()
    for i,key in enumerate(groups()):
        source = PRIOR/f'labels-{i}.json'
        if digest(source)!=prior['files'][source.name]:
            raise ValueError('Changed original labels')
        original = read(source)
        if original['group']!=key:
            raise ValueError('Wrong training group')
        states.extend(dict(group=key,new=False,**s) for s in original['states'])
        seen = {0,340}
        for phase in PHASES:
            path = shard_path(i,phase)
            d = read(path)
            if (d['model']!=digest(MODEL) or d['group']!=key or d['config']!=CONFIG
                    or set(d['starts']) & seen or len(d['starts'])!=len(set(d['starts']))):
                raise ValueError('Overlapping starts or changed training evidence')
            seen.update(d['starts'])
            counts['starts'] += len(d['starts'])
            counts.update(d['counts'])
            files[path.name] = digest(path)
            for s in d['states']:
                if not s['rejected'] or s['gate']>0 or not s['visits'] or len(s['trials'])!=2:
                    raise ValueError('Not a natural rejection')
                for lag,t in enumerate(s['trials']):
                    if lag in {v[1] for v in s['visits']}:
                        counts['same_delay']+=1
                        counts['same_delay_harm']+=signed(t)<0
                        counts['same_delay_loss']+=t['delta']<0
                states.append(dict(group=key,new=True,**s))
    if counts['rejected']!=counts['previous']+sum(len(s['visits']) for s in states if s['new']):
        raise ValueError('Missing rejections')
    return states,files,counts


def main():
    states,files,counts = gather()
    stats = {name:describe_subset([s for s in states if test(s)]) for name,test in (
        ('added',lambda s:s['new']),('prior_real',lambda s:not s['new'] and s['rejected']),
        ('real',lambda s:s['rejected']),('simulated',lambda s:not s['rejected']))}
    models,held = {},[]
    for key in [*groups(),'pooled']:
        training = [s for s in states if s['group']!=key]
        heads = models[key] = {m:fit_head(training,m) for m in MODES}
        for s in states:
            if s['group']!=key or not s['rejected']:
                continue
            for t in s['trials']:
                if signed(t):
                    held.append(dict(group=key,added=s['new'],sign=signed(t),delta=t['delta'],scores={
                        m:decision(heads[m],s['first'],t['next'],m) for m in MODES}))
    print(counts,stats)
    for m in MODES:
        print(m,Counter((t['sign'],t['scores'][m]>0) for t in held))
    save(FROZEN,dict(prior=digest(MODEL),files=files,counts=counts,stats=stats,models=models,
                     main=MAIN,held=held,protocol='Keep the first gate. At the next alarm only, use both '
                     'observations and differences. Train joint and current on natural rejections only. '
                     'Original joint uses the prior sample and mixed includes all states. '
                     'Equal sign mass, episode weights, double completion changes, omit ties, unit ridge.'))


if __name__=='__main__':
    main()
