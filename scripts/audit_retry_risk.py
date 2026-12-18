"""Cross future delays on external retries after freezing all veto scores."""
from concurrent.futures import ProcessPoolExecutor

from scripts.audit_sequence_pilot_handoffs import prepare
from scripts.evaluate_retry_risk import (
    ARM, EXTERNAL, FROZEN, GATE, MODEL, OUT, PLAN, PRIMARY, PRIOR, REOPEN, anchor_at, cases,
    digest, load, policy, prior_paths, read, references, save, setup,
)
from scripts.label_retry_risk import branches, check, clone, finish, observe, profiled, step


def split_delay(env,nets,future):
    base = profiled(nets,3,5)
    rows = []
    for current in (0,1):
        for arm in ('stop','wait'):
            branch = clone(env,base,current)
            if arm=='stop':
                branch.audit = env.audit[-2:-1]
                d = dict(frame=env.frame,shortlist=env.full_ranking[:2])
                branch.choices,d['checked'] = branch._search_pair(d['shortlist'],d)
                branch.audit = [d]
            check(branch.audit[-1])
            reason = step(branch)
            for later in (0,1):
                result = (dict(end=branch.frame,outcome=reason) if reason else
                          finish(clone(branch,base,later),{}))
                if current==later and result!=future[current][arm]:
                    raise ValueError('Changed constant-delay reference')
                rows.append(dict(arm=arm,current=current,later=later,
                                 position=branch.position.tolist(),**result))
    return rows


def compare(name):
    path = OUT/f'eval-{name}.json'
    data = read(path)
    if data['frozen']!=digest(FROZEN):
        raise ValueError('Changed evaluation')
    if not any(d['scores'] for d in data['paths']):
        return []
    worker,parent,models = setup()
    plan = read(PLAN)
    student = load(plan,-1)
    gate = read(GATE)['models']['pooled'][PRIMARY]
    head = read(MODEL)['models']['pooled']['first']
    reopen = read(REOPEN)['models']['pooled'][PRIOR]
    rows = []
    for (ep,c,nets,_),old,ref,d in zip(cases(name,models),prior_paths(name),references(name),
                                       data['paths'],strict=True):
        if not d['scores']:
            continue
        cls = policy(nets,student,plan['thresholds'][ARM],gate,head,reopen)
        env = prepare(anchor_at(ep,worker,c),parent,None,c['delay'],env_class=cls)
        while not env.retry:
            if step(env):
                raise ValueError('Did not reach retry')
        if (not ref['reopened'] or env.retry!=old['next'] or
                observe(env,env.initial,env.retry)!=d['risk']['obs']):
            raise ValueError('Different observation')
        future = [branches(env,profiled(nets,3,5),lag,{}) for lag in (0,1)]
        if any(future[c['delay']][arm][k]!=old[arm][k]
               for arm in ('stop','wait') for k in ('end','outcome')):
            raise ValueError('Original future did not reproduce')
        split = split_delay(env,nets,future) if {t['delta'] for t in future}=={-1,1} else []
        rows.append(dict(source=ep.source,episode=ep.number,start=c['start'],delay=c['delay'],split=split,
                         first=env.initial,retry=env.retry,future=future,risk=d['risk'],scores=d['scores']))
    return rows


if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        rows = [r for batch in pool.map(compare,EXTERNAL) for r in batch]
    save(OUT/'split.json',dict(frozen=digest(FROZEN),rows=rows,
         protocol='External paired futures for diagnosis only. No model fitting.'))
    for r in rows:
        print(r['source'],r['episode'],r['delay'],r['scores']['risk'],
              [(t['moves'],t['delta'],t['gain']) for t in r['future']])
