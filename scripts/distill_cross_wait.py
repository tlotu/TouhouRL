"""Fit compact retry decisions with equal recording mass within each sign."""
from collections import Counter

import numpy as np

from agent.short_planner import VECTORS
from scripts.collect_cross_wait import N, OUT, digest, metadata, protected, read, save, shard, signed
from scripts.distill_early_gate import score, weighted_ridge
from scripts.distill_wait_changes import (
    FROZEN as PREVIOUS, MODEL, describe_subset, features as full_features, fit_head, gather, groups,
)


FROZEN = OUT/'frozen.json'
MAIN = 'compact'
MODES = (MAIN,'compact_old','completion','wide','paired_wide','joint')
FIELDS = ('risk','risk_change','bullet_gap_8','gap_change','alignment_change',
          'proposal_distance','log_interval')


def compact(first,nxt):
    span = nxt['frame']-first['frame']
    if span<=0 or span%4:
        raise ValueError('Expected a later decision')
    a,b = first['inputs'],nxt['inputs']
    distance = np.linalg.norm(VECTORS[nxt['action']]-VECTORS[first['action']])
    return [b[0],b[0]-a[0],b[7],b[7]-a[7],b[3]-a[3],float(distance),np.log1p(span/4)]


def inputs(first,nxt,mode):
    if mode not in MODES:
        raise ValueError('Unknown head')
    if mode in ('wide','paired_wide','joint'):
        return full_features(first,nxt)
    return compact(first,nxt)


def decision(model,first,nxt,mode=MAIN):
    return None if nxt is None else score(model,inputs(first,nxt,mode))


def weights(records):
    masses = Counter()
    for g,sign,change in records:
        masses[g,sign] += 2 if change else 1
    counts = Counter(sign for g,sign in masses)
    if set(counts)!={-1,1}:
        raise ValueError('Both signs required')
    return np.array([(2 if change else 1)/(2*counts[y]*masses[g,y]) for g,y,change in records])


def fit(states,mode):
    if mode in ('joint','paired_wide'):
        return fit_head([s for s in states if mode!='joint' or not s['cross']],'joint')
    rows,x = [],[]
    for s in states:
        if not s['rejected'] or (mode=='compact_old' and s['cross']):
            continue
        for t in s['trials']:
            y = signed(t)
            if not y or (mode=='completion' and not t['delta']):
                continue
            rows.append((s['group'],y,t['delta']))
            x.append(inputs(s['first'],t['next'],mode))
    return weighted_ridge(np.stack(x),np.array([r[1] for r in rows]),weights(rows),
                          len({r[0] for r in rows}))


def corpus():
    previous,files,_ = gather()
    frozen = read(PREVIOUS)
    if frozen['files']!=files or frozen['prior']!=digest(MODEL):
        raise ValueError('Changed prior training data')
    old = [dict(s,cross=False) for s in previous if s['rejected']]
    seen = protected()
    extra,added,files,counts = [],[],{},Counter()
    for i in range(N):
        path = shard(i)
        d = read(path)
        g = d['group']
        if d['metadata']!=metadata(i) or g in seen:
            raise ValueError('Changed or overlapping recordings')
        seen.add(g)
        extra.append(g)
        files[path.name] = digest(path)
        counts.update(d['counts'])
        counts['starts']+=len(d['starts'])
        visits = set()
        for s in d['states']:
            if not s['rejected'] or s['gate']>0 or not s['visits'] or len(s['trials'])!=2:
                raise ValueError('Expected a real rejection')
            for start,lag in s['visits']:
                if start not in d['starts'] or lag not in (0,1) or (start,lag) in visits:
                    raise ValueError('Invalid prefix')
                visits.add((start,lag))
            for lag,t in enumerate(s['trials']):
                if lag in {v[1] for v in s['visits']}:
                    counts['same_delay']+=1
                    counts['same_delay_harm']+=signed(t)<0
                    counts['same_delay_loss']+=t['delta']<0
            added.append(dict(s,group=g,cross=True))
        if len(visits)!=d['counts'].get('rejected',0) or sum(d['counts'].values())!=2*len(d['starts']):
            raise ValueError('Missing prefixes')
    return old,added,extra,files,counts


def accuracy(held,mode):
    return dict(benefit=sum(r['sign']>0 and r['scores'][mode]>0 for r in held),
                harm=sum(r['sign']<0 and r['scores'][mode]<=0 for r in held),
                rescue=sum(r['delta']>0 and r['scores'][mode]>0 for r in held),
                loss=sum(r['delta']<0 and r['scores'][mode]<=0 for r in held))


def recording_rates(held,mode):
    result = {}
    for field in ('sign','delta'):
        for sign in (-1,1):
            correct,total = Counter(),Counter()
            for t in held:
                if t[field]==sign:
                    total[t['group']]+=1
                    correct[t['group']]+=(t['scores'][mode]>0)==(sign>0)
            result[f'{field}_{sign}'] = dict(groups=len(total),correct=sum(correct.values()),
                trials=sum(total.values()),mean=float(np.mean([correct[g]/v for g,v in total.items()])))
    return result


def main():
    old,added,extra,files,counts = corpus()
    states = old+added
    stats = {k:describe_subset(v) for k,v in [('old',old),('added',added),('all',states)]}
    models,held = {},[]
    prior = read(PREVIOUS)['models']
    for key in [*groups(),*extra,'pooled']:
        train = [s for s in states if s['group']!=key]
        heads = models[key] = {m:fit(train,m) for m in MODES}
        if heads['joint']!=prior.get(key,prior['pooled'])['joint']:
            raise ValueError('Changed original joint model')
        for s in states:
            if s['group']!=key:
                continue
            for t in s['trials']:
                if signed(t):
                    scores = {m:decision(head,s['first'],t['next'],m) for m,head in heads.items()}
                    held.append(dict(group=key,cross=s['cross'],sign=signed(t),delta=t['delta'],scores=scores))
    checks = {k:{m:accuracy([r for r in held if flag is None or r['cross']==flag],m)
                 for m in MODES} for k,flag in [('all',None),('old',False),('added',True)]}
    print(counts,stats,checks,flush=True)
    save(FROZEN,dict(prior=digest(MODEL),previous=digest(PREVIOUS),files=files,extra=extra,
                     counts=counts,stats=stats,models=models,main=MAIN,fields=FIELDS,held=held,checks=checks,
                     protocol='Only real rejections. Equal recording mass within sign, double weight for '
                              'completion changes within recording and sign. Omit ties. Unit ridge. '
                              'Positive score admits the next proposal once. No threshold fitting.'))


if __name__=='__main__':
    main()
