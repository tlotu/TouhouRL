"""Run the frozen estimated-delay veto on all exposed paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns

from scripts.distill_turn_returns import FROZEN, MAIN, decisions, mix, predict
from scripts.replay_turn_delays import (
    ARM, CONFIG, GATE, MODEL, OUT, PLAN, PRIMARY, PRIOR, REOPEN, anchor_at, cases,
    check, digest, estimate, fingerprint, load, observe, path_for, policy, prepare,
    read, run, save, scheduled, setup, stream, summarize, tasks,
)


def veto_for(models):
    def veto(env,a,b):
        start = perf_counter_ns()
        event = dict(retry=b,obs=observe(env,a,b),estimate=estimate(env.history,env.scene.speed))
        # Only the main model runs in the timed decision.
        value = mix(predict(models['augmented'],event),event['estimate']['p1'])
        env.timing_ms = (perf_counter_ns()-start)*1e-6
        env.turn = event,value
        return value is not None and value<0
    return veto


def evaluate(task):
    name,profile = task
    source = path_for(task)
    path = OUT/('eval-'+source.name)
    if path.exists():
        if read(path)['frozen']!=digest(FROZEN) or read(path)['source']!=digest(source):
            raise ValueError('Stale evaluation')
        return
    reference,data = read(source),read(FROZEN)
    if reference['config']!=CONFIG or reference['reopen']!=digest(REOPEN) or data['main']!=MAIN:
        raise ValueError('Different control')
    rows = reference['rows']
    results = []
    if any(r['event'] for r in rows):
        worker,parent,models = setup()
        plan,gate,wait,reopen = map(read,(PLAN,GATE,MODEL,REOPEN))
        train = isinstance(name,int)
        student = load(plan,name if train else -1)
        for (ep,c,nets,_),r in zip(cases(name,models),rows,strict=True):
            if not r['event']:
                continue
            key = fingerprint(ep)
            if ((key in data['models'])!=train or
                    (key,c['start'],c['delay'])!=(r['group'],r['start'],r['delay'])):
                raise ValueError('Changed path')
            idx = key if train else 'pooled'
            heads = data['models'][idx]
            cls = policy(nets,student,plan['thresholds'][ARM],gate['models'][idx][PRIMARY],
                         wait['models'][idx]['first'],reopen['models'][idx][PRIOR],veto_for(heads))
            delays = stream(key,c['start'],ep.end,c['delay'],profile)
            env = prepare(anchor_at(ep,worker,c),parent,None,c['delay'],env_class=scheduled(cls,delays))
            result = run(env)
            result['margin_contact'] = env.padded_contact
            event,value = env.turn
            scores = decisions(heads,event)
            if (value!=scores['scores'][MAIN] or any(r['event'][k]!=v for k,v in event.items())
                    or env.predictions!=r['predictions'] or
                    summarize(result)!=r['stop' if env.vetoed else 'take'] or
                    sum('intervention' in d for d in env.audit)!=int(not env.vetoed)):
                raise ValueError('Changed decision or branch')
            for d in env.audit:
                check(d)
            results.append(dict(group=key,start=c['start'],delay=c['delay'],ms=env.timing_ms,
                                blocked=env.vetoed,**scores,actions=result['actions']))
    save(path,dict(source=digest(source),frozen=digest(FROZEN),results=results))
    print(name,profile,len(results),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=8)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(evaluate,tasks()))
