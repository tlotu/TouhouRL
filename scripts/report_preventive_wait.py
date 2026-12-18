"""Measure recovered rescues and reintroduced losses separately."""
from collections import Counter

import numpy as np

from scripts.distill_preventive_wait import MAIN, MODEL, MODES, OUT, PRIMARY, REPORT, digest, read, save
from scripts.evaluate_early_route import EXTERNAL, GROUPS, HISTORICAL
from scripts.report_early_gate import change, completed


def waiting(row,arm):
    if arm=='stop' or not row['rejected']:
        return False
    if arm=='wait':
        return True
    value = row['scores'][arm]
    return value is not None and value>0


def metrics(rows,arm):
    counts = Counter()
    for r in rows:
        retry = waiting(r,arm)
        outcome = r['wait' if retry else 'stop']
        delta = completed(outcome)-completed(r['stop'])
        counts['complete'] += completed(outcome)
        counts['frames'] += outcome['frames']
        counts['waits'] += retry
        counts['tries'] += retry and bool(r['next'])
        counts['changed'] += retry and r['changed']
        counts['gain'] += outcome['end']-r['stop']['end']
        counts['longer'] += outcome['end']>r['stop']['end']
        counts['shorter'] += outcome['end']<r['stop']['end']
        counts['rescued'] += delta>0
        counts['lost'] += delta<0
        counts['recovered'] += r['rejected'] and change(r)==1 and completed(outcome)
        counts['protected'] += r['rejected'] and change(r)==-1 and completed(outcome)
        counts['other_rescues'] += delta>0 and change(r)!=1
        counts['other_losses'] += delta<0 and change(r)!=-1
        counts['edges'] += outcome['edges']
        counts['decisions'] += outcome['decisions']
        counts['peak'] = max(counts['peak'],outcome['peak'])
        counts['contacts'] += outcome['margin_contact'] is not None
        counts['collisions'] += outcome['outcome']=='collision'
    return dict(**counts,mean_edges=counts['edges']/counts['decisions'])


def summarize(rows):
    return dict(paths=len(rows),episodes=len({r['group'] for r in rows}),
                rejected=sum(r['rejected'] for r in rows),
                missed=sum(r['rejected'] and change(r)==1 for r in rows),
                avoided=sum(r['rejected'] and change(r)==-1 for r in rows),
                upper=sum(max(completed(r['stop']),completed(r['wait'])) for r in rows),
                **{arm:metrics(rows,arm) for arm in ('stop','wait',*MODES)})


def main():
    files,shards = {},{}
    for name in [*range(GROUPS),*EXTERNAL]:
        path = OUT/f'eval-{name}.json'
        data = read(path)
        if data['model']!=digest(MODEL):
            raise ValueError('Changed student')
        files[path.name] = digest(path)
        shards[name] = data['paths']
    train = [r for i in range(GROUPS) for r in shards[i]]
    history = [r for name in HISTORICAL for r in shards[name]]
    external = history+shards['previous']+shards['recent']
    all_rows = train+external
    if (len(all_rows)!=136 or len({r['group'] for r in all_rows})!=35
            or len({(r['group'],r['start'],r['delay']) for r in all_rows})!=136):
        raise ValueError('Incorrect replay coverage')
    refs = read(REPORT)['results']
    results = {}
    for name,rows in dict(train=train,history=history,previous=shards['previous'],
                          recent=shards['recent'],external=external).items():
        s = summarize(rows)
        old = refs[name][PRIMARY]
        if (any(s['stop'][k]!=old[k] for k in ('complete','frames','peak','decisions'))
                or s['missed']!=old['forfeited'] or s['avoided']!=old['protected']):
            raise ValueError('Changed first decision outcomes')
        results[name] = dict(**s,by_delay=[summarize([r for r in rows if r['delay']==d]) for d in (0,1)])
        print(name,s['rejected'],s['upper'],[(a,*(s[a][k] for k in
              ('complete','gain','rescued','lost','recovered','protected'))) for a in ('stop','wait',*MODES)])
    times = [r['ms'] for r in external if r['rejected']]
    cases = [dict(**{k:r[k] for k in ('source','episode','start','delay','proposal','next','scores')},
                  prior_change=change(r),wait_delta=completed(r['wait'])-completed(r['stop']),
                  gain=r['wait']['end']-r['stop']['end']) for r in external if r['rejected']]
    save(OUT/'report.json',dict(model=digest(MODEL),files=files,primary=MAIN,results=results,
         rejected=cases,head_ms=dict(n=len(times),p95=float(np.percentile(times,95)),peak=max(times)),
         protocol='First is an independent rollout. Next chooses at the next proposal using the '
                  'two verified branches. Upper chooses the better completion per path in hindsight.'))


if __name__=='__main__':
    main()
