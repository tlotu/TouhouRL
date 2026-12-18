"""Independently check rare turns with an uncloned, uncached path replay."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from scripts.audit_blind_search import run
from scripts.collect_turn_returns import (
    GROUPS, OUT, check, digest, fingerprint, intervene, observe, original, prepare, profiled,
    read, save, selected, step,
)
from scripts.distill_turn_returns import FROZEN


def probes(plan):
    # Select the first example of each pair, future delay and completion change.
    chosen = {}
    for name,sha in plan['files'].items():
        path = OUT/name
        if digest(path)!=sha:
            raise ValueError('Stale teacher file')
        i = int(path.stem.split('-')[-1])
        for j,r in enumerate(read(path)['rows']):
            for lag,t in enumerate(r['trials']):
                if t['delta']:
                    chosen.setdefault((*t['moves'],lag,t['delta']),(i,j,lag))
    grouped = defaultdict(list)
    for i,j,lag in chosen.values():
        grouped[i].append((j,lag))
    return list(grouped.items())


def replay(task):
    i,items = task
    archive = read(OUT/f'turns-{i}.json')
    ep,worker,parent,nets,_,_,_ = original(i) if i<GROUPS else prepare(i-GROUPS)
    if fingerprint(ep)!=archive['group']:
        raise ValueError('Wrong recording')
    rows = []
    for j,lag in items:
        r = archive['rows'][j]
        event = r['retry']
        for arm in ('stop','wait'):
            class Probe(profiled(nets,3,5)):
                def _search_pair(self,top,details):
                    if self.frame==event['frame'] and arm=='wait':
                        return intervene(self,event['action'],details)
                    return super()._search_pair(top,details)
            env = Probe([ep],worker,verify=True,attack_reward=True)
            env.model,env.audit,env.gate = parent,[],None
            env.reset(seed=0,options=dict(episode=0,frame=r['start'],delay=r['lag']))
            while env.frame<event['frame']:
                if step(env):
                    raise ValueError('Premature end')
            expected = r['trials'][lag]
            if (observe(env,env.history[-1],event)!=r['obs'] or
                    selected(env)!=expected['moves'][int(arm=='wait')]):
                raise ValueError('Wrong turn state')
            env.fixed_delay = lag
            result = run(env)
            if (any(result[k]!=v for k,v in expected[arm].items()) or
                    sum('intervention' in d for d in env.audit)!=int(arm=='wait')):
                raise ValueError('Changed continuation')
            for d in env.audit:
                check(d)
            rows.append(dict(i=i,j=j,lag=lag,arm=arm,**result))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=5)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        rows = [r for batch in pool.map(replay,probes(read(FROZEN))) for r in batch]
    save(OUT/'checks.json',dict(frozen=digest(FROZEN),rows=rows))
    print(len(rows))
