"""Measure incremental gains and losses among previously stopped paths."""
from collections import Counter

import numpy as np

from scripts.evaluate_reopen_wait import (
    EXTERNAL, FROZEN, GROUPS, MAIN, MODES, OUT, REPORT, digest, prior_paths, read, save, waiting,
)
from scripts.report_preventive_wait import HISTORICAL, change, completed, metrics


ARMS = ('stop','first','wait',*MODES)


def affected(row):
    return row['rejected'] and not waiting(row,'first')


def summary(rows):
    result = {a:metrics(rows,a) for a in ARMS}
    for arm in MODES:
        delta = [r for r in rows if affected(r) and waiting(r,arm)]
        rescued = sum(completed(r['wait'])>completed(r['stop']) for r in delta)
        lost = sum(completed(r['wait'])<completed(r['stop']) for r in delta)
        if (result[arm]['complete']!=result['first']['complete']+rescued-lost or
                any(waiting(r,'first') and not waiting(r,arm) for r in rows)):
            raise ValueError('Changed a positive first decision')
        result[arm].update(reopened=len(delta),added=rescued,dropped=lost)
    return result


def bounds(events,arm):
    scored = [e for e in events if e['scores'][arm] is not None]
    cuts = sorted({e['scores'][arm] for e in scored},reverse=True)
    points = []
    for cut in [None,*cuts]:
        chosen = [e for e in scored if cut is not None and e['scores'][arm]>=cut]
        points.append(dict(count=len(chosen),net=sum(e['delta'] for e in chosen),
            lost=sum(e['delta']<0 for e in chosen),
            reopened=sum(e['delta']<0 and e['prior']==-1 for e in chosen),
            recovered=sum(e['delta']>0 and e['prior']==1 for e in chosen)))
    return dict(max_new_without_loss=max(p['recovered'] for p in points if not p['lost']),
                max_new_preserving_five=max(p['recovered'] for p in points if not p['reopened']),
                max_net=max(p['net'] for p in points),frontier=points)


def diagnose(rows):
    events,ms,groups = [],[],Counter()
    for r in rows:
        groups[r['group']]+=0
        if not affected(r):
            continue
        ms.append(r['ms'])
        d = completed(r['wait'])-completed(r['stop'])
        groups[r['group']]+=d*waiting(r,MAIN)
        events.append(dict(**{k:r[k] for k in ('source','episode','start','delay','scores')},
                           initial=r['proposal']['frame'],retry=r['next'] and r['next']['frame'],
                           prior=change(r),delta=d,gain=r['wait']['end']-r['stop']['end'],
                           changed=r['changed'],extra=r['extra']))
    terminal = [r['ms'] for r in rows if not affected(r) and r['ms'] is not None]
    return dict(events=events,episodes_vs_first=groups,eligible=len(events),terminal_ms=terminal,
                offers=sum(e['retry'] is not None for e in events),
                possible=sum(e['delta']>0 for e in events),risks=sum(e['delta']<0 for e in events),
                timing_ms=dict(n=len(ms),p95=float(np.percentile(ms,95)),maximum=max(ms)),
                extra=sum(r['extra'] for r in rows),increment=sum(e['extra'] for e in events),
                bounds={m:bounds(events,m) for m in MODES})


def main():
    files,shards = {},{}
    for name in [*range(GROUPS),*EXTERNAL]:
        path = OUT/f'eval-{name}.json'
        data = read(path)
        if data['frozen']!=digest(FROZEN) or data['reference']!=digest(REPORT):
            raise ValueError('Mixed versions')
        files[path.name] = digest(path)
        rows = shards[name] = []
        for row,r in zip(prior_paths(name),data['paths'],strict=True):
            if any(row[k]!=r[k] for k in ('group','start','delay')) or affected(row)!=r['eligible']:
                raise ValueError('Changed reference path')
            row['scores'].update(r['scores'])
            row.update(ms=r['ms'],extra=r['extra'])
            if (r['result']!=row['wait' if waiting(row,MAIN) else 'stop'] or
                    (affected(row) and waiting(row,MAIN))!=r['reopened']):
                raise ValueError('Branch mismatch')
            rows.append(row)
    train = [r for i in range(GROUPS) for r in shards[i]]
    history = [r for name in HISTORICAL for r in shards[name]]
    external = history+shards['previous']+shards['recent']
    rows = train+external
    if (len(train)!=56 or len(external)!=80 or len({r['group'] for r in rows})!=35 or
            len({(r['group'],r['start'],r['delay']) for r in rows})!=136):
        raise ValueError('Missing or duplicate paths')
    results,ref = {},read(REPORT)['results']
    for name,batch in dict(train=train,history=history,previous=shards['previous'],
                           recent=shards['recent'],external=external).items():
        s = summary(batch)
        if any(s[k]!=ref[name][k] for k in ('stop','wait','first')):
            raise ValueError('Changed controls')
        results[name] = dict(**s,by_delay=[summary([r for r in batch if r['delay']==d]) for d in (0,1)])
        print(name,[(a,s[a]['complete'],s[a]['recovered'],s[a]['protected'],s[a]['gain']) for a in ARMS])
    save(OUT/'report.json',dict(frozen=digest(FROZEN),files=files,results=results,
        diagnostics=diagnose(external),primary=MAIN,protocol='First-only exception replay. Controls use '
        'the same verified branches. Threshold bounds are retrospective only.'))


if __name__=='__main__':
    main()
