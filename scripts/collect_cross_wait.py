"""Collect paired retry outcomes on disjoint archived training recordings."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from scripts.collect_added_departures import CAPTURES, LIVE, MOTION, TRAIN, load_capture, load_models
from scripts.collect_wait_changes import (
    ARM, CONFIG, FROZEN, GROUPS, OUT as PREVIOUS, PLAN, PRIMARY, digest, fingerprint,
    gated_policy, identity, key, load, pair, read, save, scan, setup, signed,
)
from scripts.evaluate_wait_changes import EXTERNAL, prior_paths


OUT = PREVIOUS/'cross-001'
SOURCES = [*TRAIN,*CAPTURES,LIVE]
N = 3*len(SOURCES)
GRID = dict(first=284,split=432,stride=4,late_stride=12,window=CONFIG['search_frames'])


def starts(ep):
    return [f for f in [0,*range(GRID['first'],GRID['split'],GRID['stride']),
                        *range(GRID['split'],ep.end,GRID['late_stride'])] if f in ep.priors]


def recording(i):
    p = SOURCES[i//3]
    options = (dict(budget_student=load_models()[1]['motion']) if p==LIVE
               else dict(include_legacy_shadows=p in CAPTURES))
    episodes = load_capture(p,read(MOTION/'frozen.json')['worker'],**options)
    if len(episodes)!=3 or episodes[i%3].number!=i%3+1:
        raise ValueError('Unexpected archive')
    return episodes[i%3]


def protected():
    excluded = {r['group'] for name in [*range(GROUPS),*EXTERNAL] for r in prior_paths(name)}
    if len(excluded)!=35:
        raise ValueError('Changed split')
    return excluded


def prepare(i):
    worker,parent,nets = setup()
    ep = recording(i)
    plan,gate = read(PLAN),read(FROZEN)
    if gate['proposal']!=digest(PLAN) or fingerprint(ep) in protected():
        raise ValueError('Incompatible training data')
    return ep,worker,parent,nets,load(plan,-1),plan['thresholds'][ARM],gate['models']['pooled'][PRIMARY]


def shard(i):
    return OUT/f'labels-{i}.json'


def metadata(i):
    p = SOURCES[i//3]
    return dict(source=str(p),episode=i%3+1,capture=digest(p),gate=digest(FROZEN),grid=GRID)


def collect(i):
    path = shard(i)
    meta = metadata(i)
    if path.exists():
        if read(path)['metadata']!=meta:
            raise ValueError('Stale cross-recording shard')
        return
    ep,worker,parent,nets,student,threshold,gate = prepare(i)
    cls = gated_policy(nets,student,threshold,gate)
    counts,roots,cache = Counter(),{},{}
    for start in starts(ep):
        for lag in (0,1):
            status,env = scan(ep,worker,parent,cls,start,lag)
            counts[status]+=1
            if status!='rejected':
                continue
            first = {k:env.gate_event[k] for k in ('frame','action','risk','inputs')}
            ident = (key(env)[1:],env.student_input.tobytes(),identity(first))
            if ident not in roots:
                trials = [pair(env,d,nets,student,threshold,cache) for d in (0,1)]
                roots[ident] = dict(first=first,trials=trials,rejected=True,visits=[],
                                    position=env.position.tolist(),gate=env.gate_event['value'])
            roots[ident]['visits'].append([start,lag])
    trials = [t for s in roots.values() for t in s['trials']]
    save(path,dict(metadata=meta,group=fingerprint(ep),starts=starts(ep),counts=counts,
                   states=list(roots.values())))
    print(i,len(starts(ep)),len(roots),Counter(signed(t) for t in trials),
          'completion losses',sum(t['delta']<0 for t in trials),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=8)
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(collect,[14,10,1,5,8,4,11,9,12,7,2,3,0,6,13]))
