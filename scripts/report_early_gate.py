"""Report preserved rescues and avoided regressions at fixed first proposals."""
from collections import Counter, defaultdict

import numpy as np

from scripts.distill_early_gate import FROZEN, MODES, OUT, PRIMARY, REPORT, digest, read, save
from scripts.evaluate_early_route import EXTERNAL, GROUPS, HISTORICAL


def completed(branch):
    return int(branch['outcome']=='trace_end')


def change(row):
    return completed(row['allow'])-completed(row['base'])


def admitted(row,arm):
    return arm=='allow' or (arm!='base' and row['scores'].get(arm,0)>0)


def metrics(rows,arm):
    decisions = [admitted(r,arm) for r in rows]
    results = [r['allow' if yes else 'base'] for r,yes in zip(rows,decisions)]
    gains = [t['end']-r['base']['end'] for r,t in zip(rows,results)]
    changes = [completed(t)-completed(r['base']) for r,t in zip(rows,results)]
    n = sum(b['decisions'] for b in results)
    by_group = Counter()
    for r,delta in zip(rows,changes):
        by_group[r['group']] += delta
    return dict(complete=sum(completed(t) for t in results),frames=sum(t['frames'] for t in results),
                gain=sum(gains),rescued=changes.count(1),lost=changes.count(-1),
                forfeited=sum(change(r)==1 and not a for r,a in zip(rows,decisions)),
                protected=sum(change(r)==-1 and not a for r,a in zip(rows,decisions)),
                admitted=sum(bool(r['proposal']) and a for r,a in zip(rows,decisions)),
                longer=sum(g>0 for g in gains),shorter=sum(g<0 for g in gains),
                episodes_up=sum(v>0 for v in by_group.values()),episodes_down=sum(v<0 for v in by_group.values()),
                peak=max(t['peak'] for t in results),decisions=n,
                mean_edges=sum(t['edges'] for t in results)/n,
                contacts=sum(t['margin_contact'] is not None for t in results),
                collisions=sum(t['outcome']=='collision' for t in results))


def summarize(rows):
    return dict(paths=len(rows),episodes=len({r['group'] for r in rows}),
                **{a:metrics(rows,a) for a in ('base','allow',*MODES)})


def diagnostic(rows):
    # An oracle may use a shared action at identical inputs, independent of order.
    buckets = defaultdict(list)
    events = []
    for r in rows:
        if not r['proposal']:
            continue
        delta = change(r)
        buckets[tuple(r['event']['inputs'])].append(delta)
        if delta:
            events.append(dict(**{k:r[k] for k in ('source','episode','start','delay','proposal','scores')},
                               delta=delta,accepted=admitted(r,PRIMARY)))
    times = [r['event']['ms'] for r in rows if r['event']]
    return dict(events=events,distinct_inputs=len(buckets),
                conflicting_inputs=sum(1 in v and -1 in v for v in buckets.values()),
                input_ceiling=sum(completed(r['base']) for r in rows)+sum(max(0,sum(v)) for v in buckets.values()),
                gate_ms=dict(n=len(times),p95=float(np.percentile(times,95)),peak=max(times)))


def main():
    shards,files = {},{}
    for name in [*range(GROUPS),*EXTERNAL]:
        path = OUT/f'eval-{name}.json'
        data = read(path)
        if data['frozen']!=digest(FROZEN):
            raise ValueError('Mixed gate models')
        files[path.name] = digest(path)
        shards[name] = data['paths']
    train = [r for i in range(GROUPS) for r in shards[i]]
    archive = [r for k in HISTORICAL for r in shards[k]]
    external = archive+shards['previous']+shards['recent']
    rows = train+external
    if (len(rows)!=136 or len({(r['group'],r['start'],r['delay']) for r in rows})!=136
            or len({r['group'] for r in rows})!=35):
        raise ValueError('Incorrect coverage')
    refs = read(REPORT)['results']
    results = {}
    for name,batch in dict(train=train,history=archive,previous=shards['previous'],
                           recent=shards['recent'],external=external).items():
        result = summarize(batch)
        for arm,key in [('base','base'),('allow','conservative')]:
            if any(result[arm][k]!=refs[name][key][k] for k in ('complete','frames','decisions','peak')):
                raise ValueError('Changed reference totals')
        results[name] = dict(**result,by_delay=[summarize([r for r in batch if r['delay']==d]) for d in (0,1)])
        print(name,[(a,*(result[a][k] for k in ('complete','rescued','lost','gain'))) for a in ('allow',*MODES)])
    save(OUT/'report.json',dict(frozen=digest(FROZEN),files=files,results=results,
         diagnostics=diagnostic(external),primary=PRIMARY,
         protocol='Independent full replay for paired. Controls select the verified recorded branch once.'))


if __name__=='__main__':
    main()
