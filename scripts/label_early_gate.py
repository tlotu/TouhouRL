"""Collect paired continuations at the first out-of-fold preventive proposal."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy

from scripts.audit_blind_search import selected, step
from scripts.audit_departure_stop_recovery import stop_state
from scripts.evaluate_early_route import (
    GROUPS, PLAN, ROOT, anchor_at, cases, check, digest, groups, load, prepare, profiled, read, run,
    save, setup, student_policy,
)


OUT = ROOT/'gate-001'
REPORT = ROOT/'report.json'
ARM = 'conservative'


def references(name):
    path = ROOT/f'eval-{name}.json'
    data,report = read(path),read(REPORT)
    if (report['plan']!=digest(PLAN) or data['plan']!=report['plan']
            or digest(path)!=report['sources'][path.name]):
        raise ValueError('Changed preventive policy evidence')
    return data['paths']


def first(env,ref):
    trigger = ref[ARM]['trigger']
    while True:
        d = env.audit[-1]
        check(d)
        if env.fired or not env.choices:
            break
        if step(env):
            if trigger:
                raise ValueError('Missed trigger')
            return False
    if not trigger:
        if env.choices or env.fired!=ref[ARM]['terminal_attempt']:
            raise ValueError('Unexpected intervention')
        return False
    pos = len(env.history)
    if (not env.fired or not env.choices or d['frame']!=trigger['frame']
            or d['risk']!=trigger['score'] or d['candidate']!=trigger['action']
            or d['tested_pair']!=trigger['pair'] or selected(env)!=trigger['executed']
            or [[a['frame'],a['request']] for a in env.history]!=ref['base']['actions'][:pos]
            or ref['base']['actions'][:pos]!=ref[ARM]['actions'][:pos]):
        raise ValueError('Held-out trigger mismatch')
    return True


def branch(root,cls,delay,allow):
    env = copy(root)
    env.__class__ = cls
    env.history,env.edges,env.times = [],[],[]
    env.fixed_delay = delay
    env.forecasts,env.delayed_checks = root.forecasts.copy(),root.delayed_checks.copy()
    # The preventive search does not call the original selector. Its state
    # is still the pre-proposal state on both branches.
    if allow:
        env.audit = [root.audit[-1]]
    else:
        env.audit = root.audit[-2:-1]
        d = dict(frame=root.frame,shortlist=root.full_ranking[:2])
        env.choices,d['checked'] = env._search_pair(d['shortlist'],d)
        env.audit = [d]
    if not env.choices:
        raise ValueError('Missing verified action')
    result = run(env)
    for d in env.audit:
        check(d)
    return result


def record(root,models,cache,states):
    d = root.audit[-1]
    previous = root.audit[-2].get('geometry',{}) if len(root.audit)>1 else {}
    key = (root.frame,root.position.tobytes(),root.buffer,root.belief,tuple(root.full_ranking),
           root.stage,root.skipped,root.coef is None,root.student_input.tobytes(),
           tuple(previous.items()),d['risk'],d['candidate'])
    if key not in cache:
        cls = profiled(models,3,5)
        trials = []
        for lag in (0,1):
            keep = branch(root,cls,lag,False)
            allow = branch(root,cls,lag,True)
            trials.append(dict(keep=keep,allow=allow,gain=allow['end']-keep['end'],
                               delta=int(allow['outcome']=='trace_end')-int(keep['outcome']=='trace_end')))
        cache[key] = len(states)
        states.append(dict(frame=root.frame,position=root.position.tolist(),**stop_state(root),
                           x=root.student_input.tolist(),risk=d['risk'],action=d['candidate'],trials=trials))
    return cache[key]


def collect(i):
    path = OUT/f'labels-{i}.json'
    if path.exists():
        if read(path)['reference']!=digest(REPORT):
            raise ValueError('Changed label sources')
        return
    worker,parent,models = setup()
    plan = read(PLAN)
    student = load(plan,i)
    refs = references(i)
    cache,states,paths = {},[],[]
    for (ep,c,nets,_),ref in zip(cases(i,models),refs,strict=True):
        if (ref['group'],ref['start'],ref['delay'])!=(groups()[i],c['start'],c['delay']):
            raise ValueError('Changed path order')
        cls = student_policy(nets,student,plan['thresholds'][ARM])
        env = prepare(anchor_at(ep,worker,c),parent,None,c['delay'],env_class=cls)
        row = dict(start=c['start'],delay=c['delay'],state=None)
        paths.append(row)
        if not first(env,ref):
            continue
        idx = row['state'] = record(env,nets,cache,states)
        trial = states[idx]['trials'][c['delay']]
        for role,arm in [('keep','base'),('allow',ARM)]:
            actual,expected = trial[role],ref[arm]
            if (actual['actions']!=expected['actions'][len(env.history):]
                    or any(actual[k]!=expected[k] for k in ('end','outcome'))
                    or sum(d['checked'] for d in env.audit[:-1])+actual['edges']!=expected['edges']):
                raise ValueError('Counterfactual failed natural path replay')
    save(path,dict(reference=digest(REPORT),group=groups()[i],states=states,paths=paths))
    print(i,len(states),[t['gain'] for s in states for t in s['trials']],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=7)
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(collect,range(GROUPS)))
