"""Label one natural reopening per training recording with paired futures."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.audit_robust_turns import OUT as ROOT, check, clone, follow, intervene, profiled, selected, step
from scripts.distill_retry_risk import gather
from scripts.label_retry_risk import (
    GROUPS, LABELS, REOPEN, digest, fingerprint, observe, original, policy, prepare, read, save,
)
from scripts.replay_turn_delays import stream


OUT = ROOT/'student-001'
FUTURES = ('fixed','persistent','independent')


def sample():
    rows,_,keys = gather()
    labels = read(LABELS)['states']
    result = []
    for i,g in enumerate(keys):
        candidates = [r for r in rows if r['group']==g and r['value']>0 and
                      any(d==r['lag'] for _,d in labels[r['index']]['visits'])]
        if candidates:
            r = min(candidates,key=lambda r:(r['retry']['frame'],r['index'],r['lag']))
            result.append((i,r))
    return result


def inputs(x,top,proposal):
    return np.column_stack((x[top],np.arange(len(top))/4.,np.array(top)==proposal))


def collect(task):
    i,r = task
    source = read(LABELS)['states'][r['index']]
    path = OUT/f'labels-{i}.json'
    if path.exists():
        data = read(path)
        if data['root']!=r or data['reopen']!=digest(REOPEN):
            raise ValueError('Stale pilot labels')
        return
    ep,worker,parent,nets,student,threshold,gate = original(i) if i<GROUPS else prepare(i-GROUPS)
    if fingerprint(ep)!=r['group'] or read(REOPEN)['labels']!=digest(LABELS):
        raise ValueError('Different training split')
    start,delay = next(v for v in source['visits'] if v[1]==r['lag'])
    cls = policy(nets,student,threshold,gate,None)
    env = cls([ep],worker,verify=True,attack_reward=True)
    env.model,env.audit,env.gate = parent,[],None
    env.reset(seed=0,options=dict(episode=0,frame=start,delay=delay))
    while not env.retry:
        if step(env):
            raise ValueError('Missing natural retry')
    if (env.initial!=r['first'] or env.retry!=r['retry'] or observe(env,env.initial,env.retry)!=r['obs']
            or sum('intervention' in d for d in env.audit)!=1):
        raise ValueError('Changed paired state')
    top,base = env.full_ranking[:5],profiled(nets,3,5)
    actions = {}
    for a in top:
        branch = clone(env,base,0)
        d = dict(frame=env.frame,shortlist=top[:2])
        branch.audit = [d]
        branch.choices,d['checked'] = intervene(branch,a,d)
        check(d)
        if selected(branch)==a:
            actions[a] = branch
    trials = []
    for family in FUTURES:
        for initial in (0,1):
            seq = stream(r['group'],0,ep.end,initial,family)
            cache = {}
            outcomes = {str(a):follow(clone(branch,base,initial),seq,cache) for a,branch in actions.items()}
            if family=='fixed':
                expected = r['trials'][initial]
                actual = outcomes[str(expected['moves'][1])]
                if any(actual[k]!=v for k,v in expected['wait'].items()):
                    raise ValueError('Changed fixed teacher continuation')
            trials.append(dict(family=family,initial=initial,outcomes=outcomes))
    save(path,dict(root=r,reopen=digest(REOPEN),top=top,start=start,end=ep.end,
                   inputs=inputs(env.student_input,top,env.retry['action']).tolist(),trials=trials))
    print(i,env.frame,len(actions),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=7)
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(collect,sample()))
