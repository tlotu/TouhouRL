"""Learn separate long-run action advantages for each future delay."""
from collections import Counter, defaultdict

import numpy as np

from agent.short_planner import VECTORS
from scripts.collect_turn_returns import CAPS, CONFIG, OUT, PREVIOUS, digest, read, save
from scripts.distill_early_gate import weighted_ridge, score
from scripts.distill_retry_risk import gather


FROZEN = OUT/'frozen.json'
MIN_GROUPS = 4
MAIN = 'estimated'
MODES = (MAIN,'equal','global','original')


def pair_key(row):
    # The selected baseline action is unknown before search.
    requested = np.asarray(row['obs']['queue'][2:4])
    ids = np.flatnonzero(np.all(np.isclose(VECTORS,requested,atol=1e-6),axis=1))
    return f"{int(ids[0])}-{row['retry']['action']}" if len(ids)==1 else 'unknown'


def inputs(row):
    b,o = row['retry'],row['obs']
    q = np.asarray(o['queue'])
    u,v = VECTORS[b['action']],np.asarray(o['motion'])
    return np.concatenate((b['inputs'],u,v,q[:2],q[6:],o['gaps'],o['leader'],
                           [u@v,np.linalg.norm(v-q[2:4]),u@q[:2]]))


def returns(row):
    return np.array([t['delta']+.25*np.tanh(t['gain']/128.) for t in row['trials']])


def training():
    old,files,keys = gather()
    if read(PREVIOUS)['files']!=files:
        raise ValueError('Changed base supervision')
    added,hashes = [],{}
    for i,g in enumerate(keys):
        path = OUT/f'turns-{i}.json'
        d = read(path)
        if d['previous']!=digest(PREVIOUS) or d['config']!=CONFIG or d['group']!=g:
            raise ValueError('Stale turn evidence')
        hashes[path.name] = digest(path)
        counts = Counter()
        for r in d['rows']:
            pair = tuple(r['trials'][0]['moves'])
            counts[pair]+=1
            if (r['group']!=g or counts[pair]>CAPS[pair] or len(r['trials'])!=2
                    or r['retry']['action']!=pair[1] or any(tuple(t['moves'])!=pair or
                    t['delta']!=int(t['wait']['outcome']=='trace_end')-int(t['stop']['outcome']=='trace_end')
                    or t['gain']!=t['wait']['end']-t['stop']['end'] for t in r['trials'])):
                raise ValueError('Invalid paired labels')
            added.append(r)
    return old,added,keys,hashes


def examples(rows):
    unique = defaultdict(list)
    for r in rows:
        unique[r['group'],pair_key(r),tuple(inputs(r))].append(returns(r))
    return [(g,p,x,np.mean(y,axis=0)) for (g,p,x),y in unique.items()]


def fit(rows):
    groups = Counter(r[0] for r in rows)
    if len(groups)<MIN_GROUPS:
        return None
    x = np.array([r[2] for r in rows])
    y = np.array([r[3] for r in rows])
    w = np.array([1/(len(groups)*groups[r[0]]) for r in rows])
    return [weighted_ridge(x,col,w,len(groups)) for col in y.T]


def heads(rows,key):
    train = [r for r in rows if r[0]!=key]
    buckets = defaultdict(list)
    for r in train:
        buckets[r[1]].append(r)
    return dict(shared=fit(train),local={p:m for p,part in buckets.items() if (m:=fit(part))})


def predict(model,row,shared=False):
    head = model['shared'] if shared else model['local'].get(pair_key(row))
    if head is None:
        return None
    x = inputs(row)
    return [score(m,x) for m in head]


def mix(values,p1):
    return None if values is None else (1-p1)*values[0]+p1*values[1]


def decisions(models,row):
    values = predict(models['augmented'],row)
    p = row['estimate']['p1']
    scores = dict(estimated=mix(values,p),equal=mix(values,.5),
                  original=mix(predict(models['original'],row),p),
                  **{'global':mix(predict(models['augmented'],row,True),p)})
    return dict(pair=pair_key(row),values=values,scores=scores)


def stats(rows):
    return dict(n=len(rows),groups=len({r['group'] for r in rows}),
                both=Counter(','.join(str(t['delta']) for t in r['trials']) for r in rows),
                per_delay=[dict(wins=sum(r['trials'][d]['delta']>0 for r in rows),
                                losses=sum(r['trials'][d]['delta']<0 for r in rows)) for d in (0,1)])


def main():
    old,added,keys,files = training()
    sets = dict(augmented=examples(old+added),original=examples(old))
    models = {g:{m:heads(rows,g) for m,rows in sets.items()} for g in [*keys,'pooled']}
    stats_by_pair = {f'{a}-{b}':stats([r for r in added if r['trials'][0]['moves']==[a,b]])
                     for a,b in CAPS}
    held = []
    for name,rows in [('visits',old),('turns',added)]:
        for r in rows:
            h = models[r['group']]
            held.append(dict(source=name,group=r['group'],pair=pair_key(r),active=r.get('value',0)>0,
                moves=r['trials'][0]['moves'],delta=[t['delta'] for t in r['trials']],
                values={m:predict(model,r) for m,model in h.items()}))
    print(stats_by_pair,len(sets['augmented']),list(models['pooled']['augmented']['local']))
    save(FROZEN,dict(previous=digest(PREVIOUS),main=MAIN,files=files,added=stats(added),
         pairs=stats_by_pair,models=models,held=held,min_groups=MIN_GROUPS,
         protocol='Two future delay returns: completion change plus 0.25*tanh(frame gain/128). '
                  'Equal episode mass, average identical inputs, unit ridge. Separate by previous '
                  'request and proposal, retain reopening below four recordings. Negative expected '
                  'advantage vetoes. No realized delay, verified choices or external labels in inputs.'))


if __name__=='__main__':
    main()
