"""Rebuild paired long-term labels only where the frozen wait policy stopped."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from scripts.collect_cross_wait import prepare
from scripts.collect_wait_changes import GROUPS, PRIOR, fingerprint
from scripts.distill_cross_wait import (
    FROZEN as CROSS, MODEL, OUT as BASE, corpus, digest, groups, read, save, score,
)
from scripts.report_early_gate import completed
from scripts.verify_wait_changes import original, replay


OUT = BASE/'reopen-001'
LABELS = OUT/'labels.json'


def relabel(t):
    stop,wait = t['stop'],t['wait']
    delta = completed(wait)-completed(stop)
    gain = wait['end']-stop['end']
    if (delta,gain)!=(t['delta'],t['gain']) or ((delta or gain) and not t['next']):
        raise ValueError('Changed paired outcome')
    return dict(delta=delta,gain=gain,next=t['next'],**{
        k:{field:t[k][field] for field in ('end','outcome')} for k in ('stop','wait')})


def collect():
    old,added,extra,files,_ = corpus()
    cross,prior = read(CROSS),read(MODEL)
    if cross['files']!=files or extra!=cross['extra'] or cross['prior']!=digest(MODEL):
        raise ValueError('Changed source labels')
    keys = groups()+extra
    sources = {}
    for i,g in enumerate(groups()):
        d = read(PRIOR/f'labels-{i}.json')
        geometry = read(PRIOR.parent/f'labels-{i}.json')
        if digest(PRIOR.parent/f'labels-{i}.json')!=d['source']:
            raise ValueError('Changed original geometry')
        for j,s in enumerate(d['states']):
            if s['rejected']:
                visits = [[r['start'],r['delay']] for r in d['paths'] if r['state']==j]
                sources[g,s['first']['frame'],tuple(s['first']['inputs'])] = (
                    visits,geometry['states'][j]['position'])
    states = []
    for s in old+added:
        g,a = s['group'],s['first']
        head = prior['models'].get(g,prior['models']['pooled'])['first']
        value = score(head,a['inputs'])
        if value>0:
            continue
        visits,pos = ((s['visits'],s['position']) if 'visits' in s else
                      sources[g,a['frame'],tuple(a['inputs'])])
        states.append(dict(group=g,first=a,visits=visits,position=pos,value=value,rejected=True,
                           trials=[relabel(t) for t in s['trials']]))
    save(LABELS,dict(cross=digest(CROSS),prior=digest(MODEL),keys=keys,states=states))


def checks(i):
    data = read(LABELS)
    key = data['keys'][i]
    path = OUT/f'checked-{i}.json'
    if path.exists():
        if read(path)['labels']!=digest(LABELS):
            raise ValueError('Changed completion labels')
        return
    trials = [(j,s,lag,t) for j,s in enumerate(data['states']) if s['group']==key
              for lag,t in enumerate(s['trials']) if t['delta']]
    def load(index):
        result = original(index) if index<GROUPS else prepare(index-GROUPS)
        if fingerprint(result[0])!=key:
            raise ValueError('Wrong recording')
        return result
    results = replay(i,trials,load)
    save(path,dict(labels=digest(LABELS),results=results))
    print(i,len(results),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=9)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if not LABELS.exists():
        collect()
    data = read(LABELS)
    if data['cross']!=digest(CROSS) or data['prior']!=digest(MODEL):
        raise ValueError('Stale labels')
    order = sorted(range(len(data['keys'])),key=lambda i:-sum(
        abs(t['delta']) for s in data['states'] if s['group']==data['keys'][i] for t in s['trials']))
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(checks,order))
