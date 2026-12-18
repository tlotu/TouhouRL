"""Search for early alarm states with downward requests on training recordings."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy

from scripts.collect_turn_returns import (
    GROUPS, LABELS, OUT, check, digest, features, fingerprint, observe, original, predict,
    prepare, profiled, read, save, selected, step, teacher, trial,
)
from scripts.distill_turn_returns import FROZEN, inputs


EXTRA = OUT/'alarms'
GRID = dict(first=280,last=376,step=4,window=20,cap=4)


def scan(i):
    path = EXTRA/f'alarms-{i}.json'
    if path.exists():
        if read(path)['grid']!=GRID or read(path)['parent']!=digest(FROZEN):
            raise ValueError('Stale early alarm scan')
        return
    group = read(LABELS)['keys'][i]
    ep,worker,parent,nets,student,threshold,_ = original(i) if i<GROUPS else prepare(i-GROUPS)
    if fingerprint(ep)!=group:
        raise ValueError('Different training episode')
    excluded = {tuple(inputs(r)) for r in read(OUT/f'turns-{i}.json')['rows']}
    cls = teacher(nets)
    found,counts = {},Counter()
    for start in range(GRID['first'],GRID['last'],GRID['step']):
        if start not in ep.priors:
            continue
        for delay in (0,1):
            env = cls([ep],worker,verify=True,attack_reward=True)
            env.model,env.audit,env.gate = parent,[],None
            env.reset(seed=0,options=dict(episode=0,frame=start,delay=delay))
            while env.choices and env.frame<=min(start+GRID['window'],GRID['last']):
                check(env.audit[-1])
                top = env.full_ranking[:5]
                if (env.history and env.history[-1]['request']==5 and
                        selected(env)!=4 and 4 in top):
                    counts['eligible']+=1
                    risk,best = predict(student,env.student_input,top)
                    if risk>=threshold:
                        event = dict(frame=env.frame,risk=risk,action=4,
                                     inputs=features(env.student_input,top,4,risk).tolist())
                        row = dict(start=start,lag=delay,retry=event,preferred=best,previous=5,
                                   obs=observe(env,env.history[-1],event),group=group)
                        key = tuple(inputs(row))
                        counts['alerts']+=1
                        if key not in excluded and key not in found:
                            snapshot = copy(env)
                            snapshot.audit,snapshot.history = env.audit[-2:],env.history[-1:]
                            found[key] = (best==4,selected(env)==5,-env.frame,risk),snapshot,row
                if step(env):
                    break
    cache,rows,base = {},[],profiled(nets,3,5)
    for _,env,row in sorted(found.values(),key=lambda item:item[0],reverse=True):
        trials = trial(env,base,4,cache)
        if trials:
            rows.append(dict(row,trials=trials))
            if len(rows)>=GRID['cap']:
                break
    save(path,dict(group=group,parent=digest(FROZEN),grid=GRID,rows=rows,counts=counts))
    print(i,counts,len(rows),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=11)
    EXTRA.mkdir(exist_ok=True)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(scan,range(len(read(LABELS)['keys']))))
