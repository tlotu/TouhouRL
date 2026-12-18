"""Mine rare verified turns on unmodified training rollouts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy

from scripts.distill_early_gate import features
from scripts.distill_early_route import predict
from scripts.distill_retry_risk import FROZEN as PREVIOUS
from scripts.label_early_route import intervene, teacher
from scripts.label_retry_risk import (
    GROUPS, LABELS, OUT as BASE, check, clone, digest, fingerprint, finish, observe,
    original, prepare, profiled, read, save, selected, step,
)


OUT = BASE/'turn-001'
CAPS = {(5,4):5,(5,6):2,(4,5):2}
CONFIG = dict(starts=[272,300,320,348,376,484,536,716],window=44,
              caps=[[*pair,n] for pair,n in CAPS.items()])


def candidates(ep,worker,parent,nets,student):
    cls = teacher(nets)
    found = {}
    for start in CONFIG['starts']:
        if start not in ep.priors:
            continue
        for delay in (0,1):
            env = cls([ep],worker,verify=True,attack_reward=True)
            env.model,env.audit,env.gate = parent,[],None
            env.reset(seed=0,options=dict(episode=0,frame=start,delay=delay))
            while env.choices and env.frame-start<=CONFIG['window']:
                check(env.audit[-1])
                move = selected(env)
                top = env.full_ranking[:5]
                for (before,after) in CAPS:
                    if before!=move or after not in top or not env.history:
                        continue
                    risk,argmax = predict(student,env.student_input,top)
                    event = dict(frame=env.frame,risk=risk,action=after,
                                 inputs=features(env.student_input,top,after,risk).tolist())
                    obs = observe(env,env.history[-1],event)
                    ident = (move,after,env.frame,tuple(event['inputs']),tuple(obs['motion']),
                             tuple(obs['queue']),tuple(obs['gaps']),tuple(obs['leader']))
                    if ident in found:
                        continue
                    snapshot = copy(env)
                    snapshot.audit = env.audit[-2:]
                    snapshot.history = env.history[-1:]
                    priority = (env.history[-1]['request']==before,argmax==after,risk)
                    meta = dict(start=start,lag=delay,retry=event,obs=obs,preferred=argmax,
                                previous=env.history[-1]['request'])
                    found[ident] = priority,(before,after),snapshot,meta
                if step(env):
                    break
    return sorted(found.values(),key=lambda item:item[0],reverse=True)


def trial(env,base,after,cache):
    take = clone(env,base,0)
    take.skipped,take.coef = env.before
    d = dict(frame=env.frame,shortlist=env.full_ranking[:2])
    take.audit = [d]
    take.choices,d['checked'] = intervene(take,after,d)
    check(d)
    if selected(take)!=after:
        return None
    results = []
    for delay in (0,1):
        stop = finish(clone(env,base,delay),cache)
        wait = finish(clone(take,base,delay),cache)
        delta = int(wait['outcome']=='trace_end')-int(stop['outcome']=='trace_end')
        results.append(dict(stop=stop,wait=wait,moves=[selected(env),after],delta=delta,
                            gain=wait['end']-stop['end']))
    return results


def collect(i):
    path = OUT/f'turns-{i}.json'
    key = read(LABELS)['keys'][i]
    if path.exists():
        d = read(path)
        if d['config']!=CONFIG or d['group']!=key or d['previous']!=digest(PREVIOUS):
            raise ValueError('Stale turn shard')
        return
    ep,worker,parent,nets,student,_,_ = original(i) if i<GROUPS else prepare(i-GROUPS)
    if fingerprint(ep)!=key:
        raise ValueError('Non-training episode')
    base = profiled(nets,3,5)
    cache,rows,counts = {},[],Counter()
    found = candidates(ep,worker,parent,nets,student)
    for _,pair,env,meta in found:
        if counts[pair]>=CAPS[pair]:
            continue
        trials = trial(env,base,pair[1],cache)
        if trials:
            counts[pair]+=1
            rows.append(dict(**meta,group=key,trials=trials))
    save(path,dict(group=key,previous=digest(PREVIOUS),config=CONFIG,candidates=len(found),rows=rows))
    print(i,len(found),len(rows),counts[5,4],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=11)
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(collect,range(len(read(LABELS)['keys']))))
