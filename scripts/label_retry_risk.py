"""Fork future input delays at the second proposal, before intervention."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from agent.short_planner import VECTORS
from scripts.collect_wait_changes import check, clone, finish, profiled, selected, step
from scripts.distill_reopen_wait import FROZEN as REOPEN, MAIN, score
from scripts.evaluate_preventive_wait import policy
from scripts.label_reopen_wait import (
    GROUPS, LABELS, OUT as BASE, digest, fingerprint, original, prepare, read, relabel, save,
)


OUT = BASE/'risk-001'
SIZE = 7


def observe(env,a,b):
    last = env.history[-1]
    if last['frame']+4!=env.frame or b['frame']!=env.frame or a['frame']>=env.frame:
        raise ValueError('Inconsistent observation history')
    motion = (np.asarray(last['end'])-last['start'])/(4*env.scene.speed)
    queues = sorted(env.belief,key=lambda q:(q.requested,q.applied,q.pending))
    # Use the belief inferred from movement, never the simulator's hidden buffer.
    queue = np.mean([[*VECTORS[q.applied],*VECTORS[q.requested],
                      *VECTORS[q.pending[0] if q.pending else q.applied],
                      float(bool(q.pending)),len(q.pending)] for q in queues],axis=0)
    x = env.student_input[b['action']]
    top = env.student_input[env.full_ranking[0]]
    return dict(motion=motion.tolist(),queue=queue.tolist(),gaps=x[[10,15,20,29,31]].tolist(),
                leader=top[[10,15,20,29,31]].tolist())


def branches(env,base,delay,cache):
    take,keep = (clone(env,base,delay) for _ in range(2))
    keep.audit = env.audit[-2:-1]
    d = dict(frame=env.frame,shortlist=env.full_ranking[:2])
    keep.choices,d['checked'] = keep._search_pair(d['shortlist'],d)
    keep.audit = [d]
    if not keep.choices or not take.choices:
        raise ValueError('Invalid second proposal')
    moves = [selected(keep),selected(take)]
    stop,wait = finish(keep,cache),finish(take,cache)
    delta = int(wait['outcome']=='trace_end')-int(stop['outcome']=='trace_end')
    return dict(stop=stop,wait=wait,delta=delta,gain=wait['end']-stop['end'],moves=moves)


def tasks(data):
    parts = []
    for i,g in enumerate(data['keys']):
        ids = [j for j,s in enumerate(data['states']) if s['group']==g and
               any(t['next'] is not None for t in s['trials'])]
        parts.extend((i,k,ids[k:k+SIZE]) for k in range(0,len(ids),SIZE))
    return sorted(parts,key=lambda task:-len(task[2]))


def path_for(task):
    return OUT/f'labels-{task[0]}-{task[1]}.json'


def collect(task):
    i,_,indices = task
    path = path_for(task)
    if path.exists():
        d = read(path)
        if d['reopen']!=digest(REOPEN) or d['indices']!=indices:
            raise ValueError('Stale labels')
        return
    data,frozen = read(LABELS),read(REOPEN)
    group = data['keys'][i]
    ep,worker,parent,nets,student,threshold,gate = original(i) if i<GROUPS else prepare(i-GROUPS)
    if frozen['labels']!=digest(LABELS) or fingerprint(ep)!=group:
        raise ValueError('Different training inputs')
    cls,base = policy(nets,student,threshold,gate,None),profiled(nets,3,5)
    cache,rows = {},[]
    for j in indices:
        s = data['states'][j]
        start,delay = s['visits'][0]
        value = score(frozen['models'][group][MAIN],s['first']['inputs'])
        for lag,t in enumerate(s['trials']):
            if t['next'] is None:
                continue
            env = cls([ep],worker,verify=True,attack_reward=True)
            env.model,env.audit,env.gate = parent,[],None
            env.reset(seed=0,options=dict(episode=0,frame=start,delay=delay))
            while not env.initial:
                if step(env):
                    raise ValueError('Missing first proposal')
            if env.closed or env.initial!=s['first'] or env.position.tolist()!=s['position']:
                raise ValueError('Different first proposal')
            env.fixed_delay = lag
            while not env.retry:
                if step(env):
                    raise ValueError('Missing retry')
            if env.retry!=t['next'] or sum('intervention' in d for d in env.audit)!=1:
                raise ValueError('Different retry')
            for d in env.audit:
                check(d)
            obs = observe(env,env.initial,env.retry)
            trials = [branches(env,base,future,cache) for future in (0,1)]
            if any(trials[lag][k]!=v for k,v in relabel(t).items() if k!='next'):
                raise ValueError('Matched delay differs from frozen outcome')
            rows.append(dict(index=j,lag=lag,first=env.initial,retry=env.retry,obs=obs,
                             value=value,group=group,trials=trials))
    save(path,dict(reopen=digest(REOPEN),indices=indices,rows=rows))
    print(i,indices[0],len(rows),sum(any(t['delta']<0 for t in r['trials']) for r in rows),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=10)
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(collect,tasks(read(LABELS))))
