"""Independently replay completion losses after switching future delay."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from scripts.audit_blind_search import run
from scripts.label_retry_risk import (
    GROUPS, LABELS, OUT, check, digest, observe, original, path_for, policy, prepare, read,
    save, step, tasks,
)


def verify(task):
    source = path_for(task)
    dest = OUT/f'checked-{task[0]}-{task[1]}.json'
    if dest.exists():
        if read(dest)['source']!=digest(source):
            raise ValueError('Stale checks')
        return
    cases = [r for r in read(source)['rows'] if r['trials'][1-r['lag']]['delta']<0]
    results = []
    if cases:
        data = read(LABELS)
        i = task[0]
        ep,worker,parent,nets,student,threshold,gate = original(i) if i<GROUPS else prepare(i-GROUPS)
        for row in cases:
            root = data['states'][row['index']]
            start,delay = root['visits'][0]
            for arm in ('stop','wait'):
                def veto(env,a,b):
                    if a!=row['first'] or b!=row['retry'] or observe(env,a,b)!=row['obs']:
                        raise ValueError('Different pre-search features')
                    return arm=='stop'
                # Force reopening for both reference branches, then apply the chosen veto.
                cls = policy(nets,student,threshold,gate,dict(coef=[0.]*12,bias=-1.),
                             dict(coef=[0.]*12,bias=1.),veto)
                env = cls([ep],worker,verify=True,attack_reward=True)
                env.model,env.audit,env.gate = parent,[],None
                env.reset(seed=0,options=dict(episode=0,frame=start,delay=delay))
                while not env.initial:
                    if step(env):
                        raise ValueError('Missing rejection')
                env.fixed_delay = row['lag']
                while not env.retry:
                    if step(env):
                        raise ValueError('Missing retry')
                env.fixed_delay = 1-row['lag']
                expected = row['trials'][env.fixed_delay][arm]
                result = run(env)
                if (any(result[k]!=v for k,v in expected.items()) or
                        sum('intervention' in d for d in env.audit)!=int(arm=='wait')):
                    raise ValueError('Changed teacher branch')
                for d in env.audit:
                    check(d)
                results.append(dict(index=row['index'],lag=row['lag'],arm=arm,**result))
    save(dest,dict(source=digest(source),results=results))
    print(task[:2],len(results),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=6)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(verify,tasks(read(LABELS))))
