"""Replay the frozen ranker only where a reopened retry can execute."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns

import numpy as np

from scripts.distill_robust_turns import CONFIG, FROZEN, OUT, choose
from scripts.label_robust_turns import inputs
from scripts.replay_turn_delays import (
    ARM, CONFIG as DELAYS, EXTERNAL, GATE, MODEL, OUT as BASE, PLAN, PRIMARY, PRIOR,
    PROFILES, REOPEN, anchor_at, cases, check, digest, fingerprint, load, observe,
    path_for, policy, prepare, read, run, save, scheduled, setup, stream, summarize,
)


def rerank(coef):
    def select(env,first,retry):
        start = perf_counter_ns()
        top = env.full_ranking[:5]
        proposal = retry['action']
        pick = choose(coef,top,inputs(env.student_input,top,proposal),proposal)
        env.ms = (perf_counter_ns()-start)*1e-6
        env.decision = dict(proposal=proposal,pick=pick,top=top,frame=env.frame,
                            obs=observe(env,first,retry))
        return pick
    return select


def evaluate(task):
    name,profile = task
    source = path_for(task)
    prior = BASE/('eval-'+source.name)
    model,ref = read(FROZEN),read(source)
    if (model['config']!=CONFIG or model['reopen']!=digest(REOPEN) or ref['config']!=DELAYS
            or ref['reopen']!=model['reopen'] or read(prior)['source']!=digest(source)
            or digest(prior)!=read(BASE/'report.json')['files'][prior.name]):
        raise ValueError('Changed reference')
    rows = ref['rows']
    if any(r['group'] in model['groups'] for r in rows):
        raise ValueError('Training overlap')
    results = []
    if any(r['event'] for r in rows):
        worker,parent,models = setup()
        plan,gate,wait,reopen = map(read,(PLAN,GATE,MODEL,REOPEN))
        student = load(plan,-1)
        for (ep,c,nets,_),r in zip(cases(name,models),rows,strict=True):
            event = r['event']
            if not event:
                continue
            if (fingerprint(ep),c['start'],c['delay'])!=(r['group'],r['start'],r['delay']):
                raise ValueError('Different path')
            cls = policy(nets,student,plan['thresholds'][ARM],gate['models']['pooled'][PRIMARY],
                         wait['models']['pooled']['first'],reopen['models']['pooled'][PRIOR],
                         rerank=rerank(model['coef']))
            delays = stream(r['group'],c['start'],ep.end,c['delay'],profile)
            env = prepare(anchor_at(ep,worker,c),parent,None,c['delay'],env_class=scheduled(cls,delays))
            result = run(env)
            result['margin_contact'] = env.padded_contact
            d = env.decision
            pos = (d['frame']-c['start'])//4
            frame,move = result['actions'][pos]
            if (env.retry!=event['retry'] or d['obs']!=event['obs'] or frame!=d['frame']
                    or env.predictions!=r['predictions'] or move not in d['top']
                    or sum('intervention' in a for a in env.audit)!=1
                    or (d['pick']==d['proposal'] and summarize(result)!=r['take'])
                    or (move==event['moves'][1] and result['end']!=r['take']['end'])):
                raise ValueError('Changed path or budget')
            for audit in env.audit:
                check(audit)
            results.append(dict(**d,ms=env.ms,move=move,result=summarize(result),actions=result['actions']))
    return dict(source=digest(source),results=results)


def aggregate(rows):
    stats = {}
    for arm in ('stop','take','student'):
        trials = [r[arm] for r in rows]
        decisions = sum(t['decisions'] for t in trials)
        stats[arm] = dict(complete=sum(t['outcome']=='trace_end' for t in trials),
                          frames=sum(t['frames'] for t in trials),decisions=decisions,
                          mean_edges=sum(t['edges'] for t in trials)/decisions,
                          peak=max(t['peak'] for t in trials),
                          contacts=sum(t['margin_contact'] is not None for t in trials))
    events = [r for r in rows if r['event']]
    stats.update(n=len(rows),events=len(events),ms95=float(np.percentile(
        [r['decision']['ms'] for r in events],95)) if events else None,
        changed=sum(r['decision']['move']!=r['event']['moves'][1] for r in events),
        rescued=sum(r['student']['end']==r['end']!=r['take']['end'] for r in rows),
        lost=sum(r['student']['end']!=r['end']==r['take']['end'] for r in rows))
    return stats


def main(jobs):
    tasks = [(n,p) for n in EXTERNAL for p in PROFILES]
    groups = {p:[] for p in PROFILES}
    sources = {}
    with ProcessPoolExecutor(jobs) as pool:
        for task,batch in zip(tasks,pool.map(evaluate,tasks),strict=True):
            source = path_for(task)
            sources[source.name] = batch['source']
            decisions = iter(batch['results'])
            for row in read(source)['rows']:
                d = next(decisions) if row['event'] else None
                groups[task[1]].append(dict(row,decision=d,student=d['result'] if d else row['take']))
            if next(decisions,None) is not None:
                raise ValueError('Extra decisions')
    stats = {p:aggregate(rows) for p,rows in groups.items()}
    for p,s in stats.items():
        print(p,s)
    save(OUT/'report.json',dict(frozen=digest(FROZEN),sources=sources,stats=stats,rows=groups))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=8)
    main(parser.parse_args().jobs)
