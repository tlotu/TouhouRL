"""Replay harmful added trials without a shared suffix cache."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from scripts.audit_blind_search import run, step
from scripts.collect_wait_changes import (
    ARM, FROZEN, GROUPS, OUT, PLAN, PRIMARY, check, digest, groups, load, read, save,
    setup, shard_path, signed, training,
)
from scripts.distill_wait_changes import PHASES
from scripts.evaluate_preventive_wait import policy


def original(i):
    worker,parent,_ = setup()
    key = groups()[i]
    ep,_,nets,_ = next(training({key}))
    plan = read(PLAN)
    return ep,worker,parent,nets,load(plan,i),plan['thresholds'][ARM],read(FROZEN)['models'][key][PRIMARY]


def verify(task):
    i,phase = task
    if phase=='cross':
        from scripts.collect_cross_wait import OUT as folder, prepare, shard
        source = shard(i)
    else:
        folder,prepare,source = OUT,original,shard_path(i,phase)
    dest = folder/f'checked-{phase}-{i}.json'
    if dest.exists():
        if read(dest)['source']!=digest(source):
            raise ValueError('Changed labels')
        return
    trials = [(j,s,lag,t) for j,s in enumerate(read(source)['states'])
              for lag,t in enumerate(s['trials']) if signed(t)<0]
    results = replay(i,trials,prepare)
    save(dest,dict(source=digest(source),results=results))
    print(i,phase,len(trials),flush=True)


def replay(i,trials,prepare):
    results = []
    if trials:
        ep,worker,parent,nets,student,threshold,gate = prepare(i)
        cls = policy(nets,student,threshold,gate,None)
        for idx,s,lag,t in trials:
            start,delay = s['visits'][0]
            for name in ('stop','wait'):
                env = cls([ep],worker,verify=True,attack_reward=True)
                env.model,env.audit,env.gate = parent,[],None
                env.reset(seed=0,options=dict(episode=0,frame=start,delay=delay))
                while not env.initial:
                    if step(env):
                        raise ValueError('Missed real rejection')
                if (env.initial!=s['first'] or env.closed or
                        ('position' in s and env.position.tolist()!=s['position'])
                        or 'intervention' in env.audit[-1]):
                    raise ValueError('Different pre-retry state')
                env.fixed_delay = lag
                env.closed = name=='stop'
                result = run(env)
                if (result['end']!=t[name]['end'] or result['outcome']!=t[name]['outcome']
                        or env.retry!=(t['next'] if name=='wait' else None)):
                    raise ValueError('Different uncached trajectory')
                for d in env.audit:
                    check(d)
                if sum('intervention' in d for d in env.audit)>int(name=='wait'):
                    raise ValueError('Repeated retry')
                results.append(dict(index=idx,delay=lag,arm=name,**result))
    return results


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=6)
    parser.add_argument('--cross',action='store_true')
    args = parser.parse_args()
    if args.cross:
        from scripts.collect_cross_wait import N
        tasks = [(i,'cross') for i in range(N)]
    else:
        tasks = [(i,p) for p in PHASES for i in range(GROUPS)]
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(verify,tasks))
