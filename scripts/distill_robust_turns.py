"""Fit a small pairwise ranker on verified training continuations only."""
import numpy as np

from scripts.label_robust_turns import FUTURES, OUT, REOPEN, digest, read, sample, save


FROZEN = OUT/'frozen.json'
CONFIG = dict(mean=.2,worst=.2,ridge=1.,margin=.05)


def targets(d):
    trials = d['trials']
    f,end = d['root']['retry']['frame'],d['end']
    if [(t['family'],t['initial']) for t in trials]!=[(p,i) for p in FUTURES for i in (0,1)]:
        raise ValueError('Unpaired labels')
    actions = [a for a in d['top'] if str(a) in trials[0]['outcomes']]
    if not actions or any(set(t['outcomes'])!=set(map(str,actions)) for t in trials):
        raise ValueError('Different verified actions')
    labels = {}
    for a in actions:
        rows = [t['outcomes'][str(a)] for t in trials]
        if any(not f<r['end']<=end or r['peak']>50 or
               (r['outcome']=='trace_end')!=(r['end']==end) for r in rows):
            raise ValueError('Bad future label')
        progress = np.array([(r['end']-f)/(end-f) for r in rows])
        count = int(sum(r['end']==end for r in rows))
        value = count/len(rows)+CONFIG['mean']*progress.mean()+CONFIG['worst']*progress.min()
        labels[a] = dict(count=count,value=float(value))
    return labels


def fit(data):
    blocks = []
    for d in data:
        labels = targets(d)
        ids = [i for i,a in enumerate(d['top']) if a in labels]
        if len(ids)<2:
            continue
        x = np.asarray(d['inputs'])[ids]
        y = np.array([r['value'] for r in labels.values()])
        a,b = np.triu_indices(len(ids),1)
        blocks.append(np.column_stack([x[a]-x[b],y[a]-y[b]])/np.sqrt(len(a)))
    if not blocks:
        raise ValueError('No trainable pairs')
    pairs = np.vstack(blocks)
    x,y = pairs[:,:-1],pairs[:,-1]
    scale = np.maximum(.05,np.linalg.norm(x,axis=0)/np.sqrt(len(blocks)))
    x = x/scale
    w = np.linalg.solve(x.T@x+CONFIG['ridge']*np.eye(x.shape[1]),x.T@y)
    return (w/scale).tolist()


def choose(coef,top,x,proposal):
    scores = np.asarray(x)@coef
    best = int(scores.argmax())
    if scores[best]-scores[top.index(proposal)]<=CONFIG['margin']:
        return proposal
    return top[best]


def held_out(d,coef):
    root,top = d['root'],d['top']
    labels = targets(d)
    proposal = root['retry']['action']
    pick = choose(coef,top,d['inputs'],proposal)
    # With a failed proposal the original first verified action wins.
    first = next(iter(labels))
    before,after = [a if a in labels else first for a in (proposal,pick)]
    if any(t['moves'][1]!=before for t in root['trials']):
        raise ValueError('Unexpected fallback')
    return dict(group=root['group'],proposal=proposal,pick=pick,before=before,after=after,
                labels=labels,old=labels[before]['count'],new=labels[after]['count'],
                best=max(v['count'] for v in labels.values()))


def main():
    data,files = [],{}
    for i,r in sample():
        path = OUT/f'labels-{i}.json'
        d = read(path)
        if d['root']!=r or d['reopen']!=digest(REOPEN):
            raise ValueError('Changed teacher')
        files[path.name] = digest(path)
        data.append(d)
    groups = [d['root']['group'] for d in data]
    if len(set(groups))!=len(data):
        raise ValueError('Repeated training group')
    rows = [held_out(d,fit(data[:i]+data[i+1:])) for i,d in enumerate(data)]
    stats = {k:sum(r[k] for r in rows) for k in ('old','new','best')}
    stats.update(n=len(rows),changed=sum(r['after']!=r['before'] for r in rows),
                 improved=sum(r['new']>r['old'] for r in rows),
                 worse=sum(r['new']<r['old'] for r in rows))
    print(stats)
    frozen = dict(config=CONFIG,reopen=digest(REOPEN),files=files,coef=fit(data),
                  groups=groups,held_out=rows,stats=stats)
    if not FROZEN.exists():
        save(FROZEN,frozen)
    elif read(FROZEN)!=dict(frozen,held_out=[dict(r,labels={str(a):v for a,v in r['labels'].items()})
                                             for r in rows]):
        raise ValueError('Frozen model changed')


if __name__=='__main__':
    main()
