"""Audit switched-delay labels and compare frozen whole-path outcomes."""
import numpy as np

from scripts.distill_retry_risk import gather
from scripts.evaluate_retry_risk import (
    EXTERNAL, FROZEN, GROUPS, MAIN, MODES, OUT, PRIOR, REPORT, digest, prior_paths,
    read, references, save,
)
from scripts.report_preventive_wait import HISTORICAL, change, completed, metrics, waiting


def checks(plan):
    rows,files,_ = gather()
    if files!=plan['files']:
        raise ValueError('Training records changed')
    expected = {(r['index'],r['lag'],arm):r['trials'][1-r['lag']][arm]
                for r in rows if r['trials'][1-r['lag']]['delta']<0 for arm in ('stop','wait')}
    n = len(expected)
    for name,sha in files.items():
        d = read(OUT/name.replace('labels-','checked-'))
        if d['source']!=sha:
            raise ValueError('Changed independent check')
        for r in d['results']:
            result = expected.pop((r['index'],r['lag'],r['arm']))
            if r['peak']>50 or any(r[k]!=v for k,v in result.items()):
                raise ValueError('Different teacher outcome')
    if expected:
        raise ValueError('Incomplete verification')
    return n


def summary(rows):
    result = {m:metrics(rows,m) for m in ('stop','first',PRIOR,*MODES)}
    for m in MODES:
        blocked = [r for r in rows if waiting(r,PRIOR) and not waiting(r,m)]
        if any(not r['exposed'] for r in blocked):
            raise ValueError('Changed protected prefix')
        fixed = sum(completed(r['stop'])>completed(r['wait']) for r in blocked)
        lost = sum(completed(r['stop'])<completed(r['wait']) for r in blocked)
        if result[m]['complete']!=result[PRIOR]['complete']+fixed-lost:
            raise ValueError('Incorrect incremental outcome')
        result[m].update(vetoes=len(blocked),fixed=fixed,lost_rescues=lost)
    return result


def diagnostics(rows):
    events = []
    for r in rows:
        if not r['exposed']:
            continue
        events.append(dict(**{k:r[k] for k in ('source','episode','start','delay','changed','risk')},
                           prior=change(r),initial=r['proposal']['frame'],retry=r['next']['frame'],
                           delta=completed(r['wait'])-completed(r['stop']),
                           gain=r['wait']['end']-r['stop']['end'],scores=r['risk_scores'],
                           stop=r['stop']['end'],wait=r['wait']['end']))
    times = [e['risk']['ms'] for e in events]
    # Can the frozen ranking separate actual losses from rescues at any cut?
    loss = [e for e in events if e['delta']<0]
    rescues = [e for e in events if e['delta']>0]
    separation = {m:min(e['scores'][m] for e in loss)>max(e['scores'][m] for e in rescues)
                  for m in MODES} if loss and rescues else {}
    return dict(events=events,losses=len(loss),rescues=len(rescues),separable=separation,
                pending=sum(e['risk']['obs']['queue'][-1]>0 for e in events),
                extra=sum(r['extra'] for r in rows),predictions=sum(r['predictions'] for r in rows),
                timing_ms=dict(n=len(times),p95=float(np.percentile(times,95)),peak=max(times)))


def main():
    plan = read(FROZEN)
    checked = checks(plan)
    files,shards = {},{}
    for name in [*range(GROUPS),*EXTERNAL]:
        path = OUT/f'eval-{name}.json'
        data = read(path)
        if data['frozen']!=digest(FROZEN) or data['reference']!=digest(REPORT):
            raise ValueError('Stale replay')
        files[path.name] = digest(path)
        rows = shards[name] = []
        for r,ref,v in zip(prior_paths(name),references(name),data['paths'],strict=True):
            if any(not r[k]==ref[k]==v[k] for k in ('group','start','delay')):
                raise ValueError('Wrong path')
            r['scores'].update(ref['scores'])
            exposed = bool(ref['reopened'] and r['next'])
            if exposed!=bool(v['scores']) or v['predictions']!=ref['predictions']:
                raise ValueError('Changed exposure')
            for m in MODES:
                r['scores'][m] = (int(v['scores'][m]<=0) if exposed else r['scores'].get(PRIOR))
            if (v['blocked']!=(exposed and not waiting(r,MAIN)) or
                    v['result']!=r['wait' if waiting(r,MAIN) else 'stop']):
                raise ValueError('Wrong branch')
            r.update(exposed=exposed,risk=v['risk'],risk_scores=v['scores'],
                     extra=ref['extra'],predictions=v['predictions'])
            rows.append(r)
    train = [r for i in range(GROUPS) for r in shards[i]]
    history = [r for name in HISTORICAL for r in shards[name]]
    external = history+shards['previous']+shards['recent']
    if (len(train)!=56 or len(external)!=80 or len({r['group'] for r in train+external})!=35 or
            len({(r['group'],r['start'],r['delay']) for r in train+external})!=136):
        raise ValueError('Missing or duplicate path')
    results,baseline = {},read(REPORT)['results']
    for name,batch in dict(train=train,history=history,previous=shards['previous'],
                           recent=shards['recent'],external=external).items():
        s = summary(batch)
        if any(baseline[name][m][k]!=v for m in ('stop','first',PRIOR) for k,v in s[m].items()):
            raise ValueError('Changed controls')
        results[name] = dict(**s,by_delay=[summary([r for r in batch if r['delay']==d]) for d in (0,1)])
        print(name,[(m,v['complete'],v['frames'],v['recovered'],v['protected']) for m,v in s.items()])
    save(OUT/'report.json',dict(frozen=digest(FROZEN),checked=checked,primary=MAIN,files=files,
        results=results,diagnostics=diagnostics(external),
        protocol='Only the main veto is rerun. All controls select verified branches. '
                 'Score separation is retrospective and does not change the threshold.'))


if __name__=='__main__':
    main()
