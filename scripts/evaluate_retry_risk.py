"""Audit a pre-search veto on reopened retries without changing the first decision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns

from scripts.distill_retry_risk import (
    FROZEN, MAIN, MODES, OUT, PRIOR, REOPEN, digest, features, read, save, score,
)
from scripts.evaluate_reopen_wait import (
    ARM, EXTERNAL, GATE, GROUPS, MODEL, PLAN, PRIMARY, anchor_at, cases, fingerprint,
    gate_paths, groups, load, policy, prior_paths, rollout, setup, summarize,
)
from scripts.label_retry_risk import BASE, observe


REPORT = BASE/'report.json'


def references(name):
    report,path = read(REPORT),BASE/f'eval-{name}.json'
    if report['frozen']!=digest(REOPEN) or report['files'][path.name]!=digest(path):
        raise ValueError('Changed reopen reference')
    return read(path)['paths']


def veto_for(model):
    def veto(env,a,b):
        start = perf_counter_ns()
        obs = observe(env,a,b)
        value = score(model,features(a,b,obs))
        elapsed = (perf_counter_ns()-start)*1e-6
        env.risk = dict(obs=obs,score=value,ms=elapsed)
        return value>0
    return veto


def validate(env,trial,gate,prior,ref,heads):
    expected = ref['reopened'] and prior['next'] is not None
    risk = getattr(env,'risk',None)
    if (env.predictions!=ref['predictions'] or
            (ref['eligible'] and env.exception!=ref['scores'][PRIOR]) or
            (prior['rejected'] and env.wait_score!=prior['scores']['first'])):
        raise ValueError('Changed frozen stop or reopening')
    if expected:
        if not risk or env.retry!=prior['next']:
            raise ValueError('Changed risk decision state')
        scores = {m:score(heads[m],features(env.initial,env.retry,risk['obs'],m)) for m in MODES}
        if scores[MAIN]!=risk['score'] or (scores[MAIN]>0)!=env.vetoed:
            raise ValueError('Incorrect risk decision')
    else:
        if risk and (env.choices or not ref['reopened'] or env.retry['frame']!=trial['end']):
            raise ValueError('Unexpected risk evaluation')
        scores = {}
    blocked = expected and env.vetoed
    result = prior['stop'] if blocked else ref['result']
    actions = gate['actions'] if blocked else ref['actions']
    if summarize(trial)!=result or actions!=trial['actions']:
        raise ValueError('Changed verified continuation')
    if blocked and any('intervention' in d for d in env.audit):
        raise ValueError('Intervention after veto')
    return dict(scores=scores,risk=risk,blocked=blocked,result=result,actions=trial['actions'],
                predictions=env.predictions)


def shard(name):
    path = OUT/f'eval-{name}.json'
    if path.exists():
        if read(path)['frozen']!=digest(FROZEN):
            raise ValueError('Stale evaluation')
        return
    worker,parent,models = setup()
    plan,gate,wait,reopen,data = map(read,(PLAN,GATE,MODEL,REOPEN,FROZEN))
    if (data['reopen']!=digest(REOPEN) or reopen['prior']!=digest(MODEL) or
            wait['gate']!=digest(GATE) or gate['proposal']!=digest(PLAN) or data['main']!=MAIN):
        raise ValueError('Stale dependencies')
    train = isinstance(name,int)
    student = load(plan,name if train else -1)
    rows = []
    for (ep,c,nets,_),old,prior,ref in zip(cases(name,models),gate_paths(name),prior_paths(name),
                                           references(name),strict=True):
        key = fingerprint(ep)
        if ((key in groups())!=train or (key in data['models'])!=train or any(
                (r['group'],r['start'],r['delay'])!=(key,c['start'],c['delay']) for r in (old,prior,ref))):
            raise ValueError('Different path or split')
        index = key if train else 'pooled'
        heads = data['models'][index]
        cls = policy(nets,student,plan['thresholds'][ARM],gate['models'][index][PRIMARY],
                     wait['models'][index]['first'],reopen['models'][index][PRIOR],veto_for(heads[MAIN]))
        env,trial = rollout(anchor_at(ep,worker,c),parent,cls,c['delay'],old)
        row = validate(env,trial,old,prior,ref,heads)
        rows.append(dict(group=key,start=c['start'],delay=c['delay'],**row))
    save(path,dict(frozen=digest(FROZEN),reference=digest(REPORT),paths=rows))
    print(name,len(rows),sum(r['blocked'] for r in rows),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=9)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(shard,[*EXTERNAL,*range(GROUPS)]))
