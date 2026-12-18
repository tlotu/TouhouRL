"""Fit a small pre-search admission head using only training recordings."""
from collections import Counter

import numpy as np

from scripts.label_early_gate import (
    ARM, OUT, PLAN, REPORT, digest, groups, read, references, save,
)


FROZEN = OUT/'frozen.json'
PRIMARY = 'paired'
MODES = (PRIMARY,'protect','observed')


def features(x,ranking,action,risk):
    # Compare with the first ranked direction, before either action is verified.
    a,b = x[action],x[ranking[0]]
    gap = a-b
    return np.array([risk,ranking.index(action),gap[2],gap[4],gap[7],
                     b[13],gap[13],gap[15],gap[20],gap[25],gap[31],
                     min(a[16],a[17])-min(b[16],b[17])],dtype=float)


def signed(trial):
    return int(trial['delta'] or np.sign(trial['gain']))


def samples(states,mode):
    result = []
    for s in states:
        for lag,t in enumerate(s['trials']):
            if mode=='observed' and lag not in s['observed']:
                continue
            y = signed(t)
            if y:
                result.append((s['group'],s['inputs'],y,t['delta']))
    return result


def fit(states,mode):
    records = samples(states,mode)
    keys = Counter(r[0] for r in records)
    x = np.stack([r[1] for r in records])
    y = np.array([r[2] for r in records])
    w = np.array([(2 if change else 1)/keys[g] for g,_,_,change in records])
    for sign in (-1,1):
        mask = y==sign
        if not mask.any():
            raise ValueError('Missing class')
        w[mask] /= 2*w[mask].sum()
    if mode=='protect':
        w *= [1.5 if change<0 else 1. for _,_,_,change in records]
        w /= w.sum()
    return weighted_ridge(x,y,w,len(keys))


def weighted_ridge(x,y,w,groups):
    mean = w @ x
    scale = np.sqrt(w @ ((x-mean)**2))
    scale[scale<1e-6] = 1.
    z = (x-mean)/scale
    a = z.T*w
    coef = np.linalg.solve(a @ z+np.eye(x.shape[1]),a @ (y-w @ y))/scale
    return dict(coef=coef.tolist(),bias=float(w @ y-mean @ coef),rows=len(y),
                groups=groups,positive=int(sum(y>0)))


def score(model,inputs):
    return float(np.dot(inputs,model['coef'])+model['bias'])


def decide(models,inputs):
    return {mode:score(m,inputs) for mode,m in models.items()}


def read_labels():
    states,paths,files = [],[],{}
    for i,key in enumerate(groups()):
        path = OUT/f'labels-{i}.json'
        data = read(path)
        if data['reference']!=digest(REPORT) or data['group']!=key:
            raise ValueError('Changed recording or source')
        files[path.name] = digest(path)
        start = len(states)
        for s in data['states']:
            x = features(np.asarray(s['x'],dtype=np.float32),s['ranking'][:5],s['action'],s['risk'])
            states.append(dict(group=key,inputs=x,trials=s['trials'],observed=set()))
        for row,ref in zip(data['paths'],references(i),strict=True):
            idx = row['state']
            event = ref[ARM]['trigger']
            if (idx is None)!=(event is None):
                raise ValueError('Missing proposal')
            if idx is not None:
                idx += start
                state = states[idx]
                state['observed'].add(row['delay'])
                t = state['trials'][row['delay']]
                if (t['gain']!=ref[ARM]['end']-ref['base']['end'] or
                        t['keep']['actions'][0]!=[event['frame'],event['original']] or
                        t['allow']['actions'][0]!=[event['frame'],event['executed']]):
                    raise ValueError('Changed trigger')
            paths.append(dict(group=key,start=row['start'],delay=row['delay'],index=idx))
    if len(paths)!=56 or sum(r['index'] is not None for r in paths)!=51 or any(not s['observed'] for s in states):
        raise ValueError('Incomplete supervision')
    return states,paths,files


def main():
    states,paths,files = read_labels()
    models = {}
    for key in [*groups(),'pooled']:
        train = [s for s in states if s['group']!=key]
        models[key] = {mode:fit(train,mode) for mode in MODES}
    for p in paths:
        if p['index'] is not None:
            state = states[p['index']]
            p.update(inputs=state['inputs'].tolist(),scores=decide(models[p['group']],state['inputs']))
    types = Counter()
    for s in states:
        signs = {signed(t) for t in s['trials']}-{0}
        types['conflict' if len(signs)==2 else 'tie' if not signs else 'allow' if 1 in signs else 'keep']+=1
    counts = Counter(signed(t) for s in states for t in s['trials'])
    print(len(states),types,counts,models['pooled'][PRIMARY]['groups'])
    save(FROZEN,dict(reference=digest(REPORT),proposal=digest(PLAN),files=files,counts=counts,
                     types=types,primary=PRIMARY,models=models,paths=paths,
                     protocol='First conservative proposal only. Reject consumes the opportunity. '
                              'Signed completion then progress. Omit ties, weight per recording, '
                              'double completion changes, balance signs, unit ridge. '
                              'Protect adds 50 percent weight to lost completions. Observed uses recorded delays.'))


if __name__=='__main__':
    main()
