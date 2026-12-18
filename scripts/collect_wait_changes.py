"""Collect real gate rejections at additional calibrated training starts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy

from scripts.audit_blind_search import selected, step
from scripts.audit_protected_departures import state_key
from scripts.distill_preventive_wait import MODEL, OUT as PRIOR, signed
from scripts.evaluate_early_gate import gated_policy
from scripts.evaluate_early_route import check, fingerprint
from scripts.label_preventive_wait import (
    ARM, FROZEN, GROUPS, PLAN, PRIMARY, after_rejection, completed, digest, groups,
    load, profiled, read, save, setup,
)
from scripts.profile_sequential_search import training


OUT = PRIOR/'changes-001'
CONFIG = dict(start=300,split=428,early_step=8,late_step=32,search_frames=64)


def starts(ep,phase=0):
    cfg = CONFIG
    if phase==4:
        frames = [*range(304,428,8),*range(512,588,8),*range(736,788,8)]
    else:
        frames = [*range(cfg['start'],cfg['split'],cfg['early_step']),
                  *range(cfg['split'],ep.end,cfg['late_step'])]
    return [f for f in frames if f!=340 and f in ep.priors]


def identity(event):
    return event['frame'],event['action'],tuple(event['inputs'])


def key(env):
    d = env.audit[-1]
    return (env.fixed_delay,state_key(env),env.stage,env.skipped,env.coef is None,
            bool(d.get('changed')),tuple(d.get('geometry',{}).items()))


def finish(env,cache):
    # Only the frozen baseline is active at this point.
    path = []
    while True:
        check(env.audit[-1])
        ident = key(env)
        if ident in cache:
            result = cache[ident]
            break
        path.append(ident)
        reason = step(env)
        if reason:
            result = dict(outcome=reason,end=env.frame)
            break
    for ident in path:
        cache[ident] = result
    return result


def clone(root,cls,lag):
    env = copy(root)
    env.__class__ = cls
    env.audit,env.history,env.edges,env.times = [root.audit[-1]],[],[],[]
    env.forecasts,env.delayed_checks = root.forecasts.copy(),root.delayed_checks.copy()
    env.fixed_delay = lag
    return env


def pair(root,lag,nets,student,threshold,cache):
    events = []
    base = profiled(nets,3,5)
    wait = clone(root,after_rejection(nets,student,threshold,root.frame,events),lag)
    stop = clone(root,base,lag)
    nxt = None
    changed = False
    while True:
        for env in (stop,wait):
            check(env.audit[-1])
        if events:
            if len(events)!=1 or events[0]['frame']<=root.frame or bool(stop.choices)!=bool(wait.choices):
                raise ValueError('Invalid second proposal')
            if wait.choices:
                nxt = events[0]
                changed = selected(stop)!=selected(wait)
            # The current choice has already been verified. Resume with no further proposal.
            wait.__class__ = base
            left,right = finish(stop,cache),finish(wait,cache)
            break
        if key(stop)!=key(wait) or stop.audit[-1]['checked']!=wait.audit[-1]['checked']:
            raise ValueError('Divergence before the next proposal')
        a,b = step(stop),step(wait)
        if a or b:
            if a!=b or stop.frame!=wait.frame:
                raise ValueError('Unexpected termination')
            left = right = dict(outcome=a,end=stop.frame)
            break
    if nxt is None and left!=right:
        raise ValueError('Changed outcome without another proposal')
    return dict(stop=left,wait=right,next=nxt,changed=changed,
                gain=right['end']-left['end'],delta=completed(right)-completed(left))


def scan(ep,worker,parent,cls,start,lag):
    env = cls([ep],worker,verify=True,attack_reward=True)
    env.model,env.audit,env.gate = parent,[],None
    env.reset(seed=0,options=dict(episode=0,frame=start,delay=lag))
    while True:
        check(env.audit[-1])
        if not env.choices:
            return 'blocked',None
        if env.gate_event:
            if env.gate_event['value']>0:
                return 'accepted',None
            if 'intervention' in env.audit[-1]:
                raise ValueError('A rejected action was executed')
            return 'rejected',env
        if env.frame-start>=CONFIG['search_frames']:
            return 'window',None
        if step(env):
            return 'end',None


def shard_path(i,phase):
    return OUT/(f'phase-{phase}-{i}.json' if phase else f'labels-{i}.json')


def collect(task):
    i,phase = task
    path = shard_path(i,phase)
    if path.exists():
        data = read(path)
        if data['config']!=CONFIG or data['model']!=digest(MODEL):
            raise ValueError('Stale training shard')
        return
    worker,parent,_ = setup()
    group = groups()[i]
    plan,gate,old = read(PLAN),read(FROZEN),read(MODEL)
    original = PRIOR/f'labels-{i}.json'
    if (old['gate']!=digest(FROZEN) or gate['proposal']!=digest(PLAN)
            or digest(original)!=old['files'][original.name]):
        raise ValueError('Changed inputs')
    student = load(plan,i)
    threshold = plan['thresholds'][ARM]
    ep,_,nets,_ = next(training({group}))
    if fingerprint(ep)!=group:
        raise ValueError('Incorrect training recording')
    cls = gated_policy(nets,student,threshold,gate['models'][group][PRIMARY])
    known = {identity(s['first']) for s in read(original)['states'] if s['rejected']}
    if phase==4:
        known.update(identity(s['first']) for s in read(shard_path(i,0))['states'])
    counts,roots,cache = Counter(),{},{}
    for start in starts(ep,phase):
        for lag in (0,1):
            status,env = scan(ep,worker,parent,cls,start,lag)
            counts[status]+=1
            if status!='rejected':
                continue
            first = {k:env.gate_event[k] for k in ('frame','action','risk','inputs')}
            if identity(first) in known:
                counts['previous']+=1
                continue
            # Deduplicate before observing outcomes. Both delays run from the same state.
            ident = (key(env)[1:],env.student_input.tobytes(),identity(first))
            if ident not in roots:
                trials = [pair(env,d,nets,student,threshold,cache) for d in (0,1)]
                roots[ident] = dict(first=first,trials=trials,rejected=True,visits=[],
                                    position=env.position.tolist(),gate=env.gate_event['value'])
            roots[ident]['visits'].append([start,lag])
    signs = Counter(signed(t) for s in roots.values() for t in s['trials'])
    save(path,dict(model=digest(MODEL),config=CONFIG,group=group,starts=starts(ep,phase),
                   counts=counts,states=list(roots.values()),signs=signs))
    print(i,phase,len(starts(ep,phase)),len(roots),signs,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=7)
    parser.add_argument('--phase',type=int,choices=(0,4),default=0)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(collect,[(i,args.phase) for i in range(GROUPS)]))
