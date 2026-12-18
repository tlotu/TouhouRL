"""Distill a one-way exception to the frozen decision to stop waiting."""
import numpy as np

from scripts.distill_cross_wait import (
    accuracy, describe_subset, full_features, recording_rates, signed, weighted_ridge, weights,
)
from scripts.label_reopen_wait import CROSS, LABELS, MODEL, OUT, digest, read, save, score


FROZEN = OUT/'frozen.json'
MAIN = 'reopen'
MODES = (MAIN,'protect','later','both','pooled_later')


def target(trials):
    # A lost completion under either delay vetoes a positive label.
    changes = {t['delta'] for t in trials}
    return -1 if -1 in changes else int(1 in changes)


def fit(train,mode):
    rows,x = [],[]
    for s in train:
        if not s['rejected'] or s['value']>0:
            raise ValueError('Non-stop root')
        a = s['first']
        if mode=='protect':
            y = target(s['trials'])
            if y:
                rows.append((s['group'],y,y))
                x.append(a['inputs'])
            continue
        for t in s['trials']:
            y = signed(t)
            if y:
                rows.append((s['group'],y,t['delta']))
                x.append(full_features(a,t['next']) if mode=='later' else a['inputs'])
    return weighted_ridge(np.stack(x),np.array([r[1] for r in rows]),weights(rows),
                          len({r[0] for r in rows}))


def exceptions(heads,a,b):
    early = score(heads[MAIN],a['inputs'])
    robust = score(heads['protect'],a['inputs'])
    if b is None:
        return dict(reopen=early,protect=robust,later=None,both=None,pooled_later=None)
    x = full_features(a,b)
    later = score(heads['later'],x)
    return dict(reopen=early,protect=robust,later=later,both=min(early,later),
                pooled_later=score(heads['pooled_later'],x))


def verify(data):
    expected = {(j,d,k):t[k] for j,s in enumerate(data['states'])
                for d,t in enumerate(s['trials']) if t['delta'] for k in ('stop','wait')}
    n,files = len(expected),{}
    for i,key in enumerate(data['keys']):
        path = OUT/f'checked-{i}.json'
        archive = read(path)
        if archive['labels']!=digest(LABELS):
            raise ValueError('Stale verification')
        files[path.name] = digest(path)
        for r in archive['results']:
            outcome = expected.pop((r['index'],r['delay'],r['arm']))
            if (data['states'][r['index']]['group']!=key or r['peak']>50 or
                    any(r[k]!=v for k,v in outcome.items())):
                raise ValueError('Changed independent replay')
    if expected:
        raise ValueError('Missing checks')
    return n,files


def main():
    data,prior,cross = read(LABELS),read(MODEL),read(CROSS)
    if data['cross']!=digest(CROSS) or data['prior']!=digest(MODEL):
        raise ValueError('Changed training split')
    n,files = verify(data)
    states = data['states']
    for s in states:
        first = prior['models'].get(s['group'],prior['models']['pooled'])['first']
        if score(first,s['first']['inputs'])!=s['value'] or s['value']>0:
            raise ValueError('Wrong stop decision')
    models,held = {},[]
    for key in [*data['keys'],'pooled']:
        train = [s for s in states if s['group']!=key]
        heads = models[key] = {m:fit(train,m) for m in (MAIN,'protect','later')}
        heads['pooled_later'] = cross['models'][key]['wide']
        for i,s in enumerate(states):
            if s['group']!=key:
                continue
            for lag,t in enumerate(s['trials']):
                if signed(t):
                    held.append(dict(group=key,index=i,lag=lag,sign=signed(t),delta=t['delta'],
                                     scores=exceptions(heads,s['first'],t['next'])))
    checks = {m:accuracy(held,m) for m in MODES}
    stats = describe_subset(states)
    print(n,stats,checks)
    save(FROZEN,dict(labels=digest(LABELS),prior=digest(MODEL),cross=digest(CROSS),checked=n,
         files=files,stats=stats,main=MAIN,models=models,held=held,checks=checks,
         recording_rates={m:recording_rates(held,m) for m in MODES},
         protocol='Keep all previous positive decisions. Only real stops train the exceptions. '
                  'Primary uses the first observation. Protect vetoes either completion loss. '
                  'Later uses both observations, both requires agreement, pooled_later reuses '
                  'the previous wide head. Strictly positive scores only. One retry at most.'))


if __name__=='__main__':
    main()
