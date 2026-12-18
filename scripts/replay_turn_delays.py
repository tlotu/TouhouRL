"""Replay common delay streams; save decisions before observing future outcomes."""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

from agent.direction_buffer import DirectionBuffer
from agent.short_planner import VECTORS
from scripts.audit_blind_search import run
from scripts.audit_sequence_pilot_handoffs import prepare
from scripts.collect_turn_returns import OUT
from scripts.evaluate_retry_risk import (
    ARM, EXTERNAL, GATE, GROUPS, MODEL, PLAN, PRIMARY, PRIOR, REOPEN, anchor_at,
    cases, digest, fingerprint, gate_paths, groups, load, policy, prior_paths, read,
    references, save, setup, summarize,
)
from scripts.label_retry_risk import LABELS, check, observe


PROFILES = dict(fixed=0.,persistent=1/16,independent=.5)
CONFIG = dict(profiles=PROFILES,history=8,decay=.75,seed=271828)


@lru_cache(maxsize=81)
def expected_motion(previous,request):
    q = DirectionBuffer(previous,previous)
    return np.stack([VECTORS[list(q.advance(request,4,d)[0])].sum(axis=0) for d in (0,1)])


def estimate(history,speed):
    # Compare the measured displacement with both key transition orders.
    past = history[-(CONFIG['history']+1):]
    total = slow = 0.
    count = 0
    for age,(last,prev) in enumerate(zip(reversed(past[1:]),reversed(past[:-1]))):
        if prev['frame']+4!=last['frame'] or prev['request']==last['request']:
            continue
        expected = expected_motion(prev['request'],last['request'])
        actual = (np.asarray(last['end'])-last['start'])/speed
        errors = np.linalg.norm(expected-actual,axis=1)
        if min(errors)>1e-4 or abs(errors[1]-errors[0])<1e-4:
            continue
        weight = CONFIG['decay']**age
        slow += weight*int(errors[1]<errors[0])
        total += weight
        count += 1
    return dict(p1=(slow+.1)/(total+.2),evidence=count)


def stream(group,start,end,initial,profile):
    token = f"{CONFIG['seed']}-{profile}-{group}-{start}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8],'little'))
    n = (end-start+3)//4
    flips = rng.random(n-1)<PROFILES[profile]
    return [initial,*((initial+flips.cumsum())%2).tolist()]


def scheduled(cls,delays):
    class Scheduled(cls):
        def step(self,action):
            self.fixed_delay = delays[(self.frame-self.start)//4]
            return super().step(action)
    return Scheduled


def replay(ep,c,nets,worker,parent,student,threshold,gate,head,reopen,profile,group):
    delays = stream(group,c['start'],ep.end,c['delay'],profile)
    anchor = anchor_at(ep,worker,c)
    def branch(block):
        observations = []
        def veto(env,a,b):
            observations.append(dict(retry=b,obs=observe(env,a,b),estimate=estimate(env.history,env.scene.speed)))
            return block
        cls = scheduled(policy(nets,student,threshold,gate,head,reopen,veto),delays)
        env = prepare(anchor,parent,None,c['delay'],env_class=cls)
        trial = run(env)
        trial['margin_contact'] = env.padded_contact
        for d in env.audit:
            check(d)
        if len(observations)>1 or sum('intervention' in d for d in env.audit)>int(not block):
            raise ValueError('Exceeded retry budget')
        return env,trial,observations
    env,take,events = branch(False)
    stop,event = take,None
    if events and env.retry['frame']<take['end']:
        event, = events
        other,stop,again = branch(True)
        pos = (env.retry['frame']-c['start'])//4
        if (events!=again or not other.vetoed or other.predictions!=env.predictions or
                take['actions'][:pos]!=stop['actions'][:pos] or len(stop['actions'])<=pos):
            raise ValueError('Inconsistent common prefix')
        # Only diagnostics see realized delays.
        event.update(current=delays[pos],future=delays[pos+1:pos+9],
                     moves=[r['actions'][pos][1] for r in (stop,take)])
    row = dict(source=ep.source,episode=ep.number,group=group,start=c['start'],delay=c['delay'],
               end=ep.end,profile=profile,switches=sum(x!=y for x,y in zip(delays,delays[1:])),
               predictions=env.predictions,reopened=bool(env.exception is not None and env.exception>0
                   and env.initial['frame']<take['end']),event=event,stop=summarize(stop),take=summarize(take))
    return row,stop,take


def path_for(task):
    name,profile = task
    return OUT/f'{profile}-{name}.json'


def collect(task):
    name,profile = task
    path = path_for(task)
    if path.exists():
        old = read(path)
        if old['config']!=CONFIG or old['reopen']!=digest(REOPEN):
            raise ValueError('Stale stream')
        return
    worker,parent,models = setup()
    plan,gate,wait,reopen = map(read,(PLAN,GATE,MODEL,REOPEN))
    if (reopen['prior']!=digest(MODEL) or wait['gate']!=digest(GATE)
            or gate['proposal']!=digest(PLAN) or reopen['labels']!=digest(LABELS)):
        raise ValueError('Changed frozen decisions')
    train = isinstance(name,int)
    student = load(plan,name if train else -1)
    rows = []
    for (ep,c,nets,_),old,prior,ref in zip(cases(name,models),gate_paths(name),prior_paths(name),
                                           references(name),strict=True):
        key = fingerprint(ep)
        if ((key in groups())!=train or (key in reopen['models'])!=train or any(
                (r['group'],r['start'],r['delay'])!=(key,c['start'],c['delay']) for r in (old,prior,ref))):
            raise ValueError('Different path or split')
        idx = key if train else 'pooled'
        row,stop,take = replay(ep,c,nets,worker,parent,student,plan['thresholds'][ARM],
                              gate['models'][idx][PRIMARY],wait['models'][idx]['first'],
                              reopen['models'][idx][PRIOR],profile,key)
        if profile=='fixed':
            if (row['take']!=ref['result'] or take['actions']!=ref['actions'] or
                    row['reopened']!=ref['reopened'] or row['predictions']!=ref['predictions']):
                raise ValueError('Changed original rollout')
            if row['reopened'] and (row['stop']!=prior['stop'] or stop['actions']!=old['actions']):
                raise ValueError('Changed veto branch')
        rows.append(row)
    save(path,dict(config=CONFIG,reopen=digest(REOPEN),rows=rows))
    print(name,profile,len(rows),flush=True)


def tasks():
    return [(n,p) for n in EXTERNAL for p in PROFILES]+[(i,'fixed') for i in range(GROUPS)]


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=10)
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(collect,tasks()))
