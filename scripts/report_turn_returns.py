"""Pair each delay-aware replay against the unchanged reopening strategy."""
from collections import Counter

import numpy as np

from scripts.check_turn_returns import probes
from scripts.distill_turn_returns import FROZEN, MAIN, MODES
from scripts.replay_turn_delays import (
    CONFIG, OUT, PROFILES, REOPEN, digest, path_for, read, save, tasks,
)


def done(branch):
    return int(branch['outcome']=='trace_end')


def blocked(row,mode):
    if mode=='reopen' or not row['event']:
        return False
    if mode=='stop':
        return True
    value = row['scores'][mode]
    return value is not None and value<0


def metrics(rows,mode):
    counts = Counter()
    for r in rows:
        base = r['take']
        veto = blocked(r,mode)
        result = r['stop'] if veto else base
        counts['complete']+=done(result)
        counts['frames']+=result['frames']
        counts['blocked']+=veto
        counts['changed']+=bool(veto and len(set(r['event']['moves']))>1)
        counts['saved']+=done(result)>done(base)
        counts['lost']+=done(result)<done(base)
        counts['gain']+=result['end']-base['end']
        counts['peak']=max(counts['peak'],result['peak'])
        counts['decisions']+=result['decisions']
        counts['edges']+=result['edges']
        counts['contacts']+=result['margin_contact'] is not None
        counts['collisions']+=result['outcome']=='collision'
    return dict(**counts,mean_edges=counts['edges']/counts['decisions'])


def summary(rows,modes=MODES):
    events = [r for r in rows if r['event']]
    informative = [r['event'] for r in events if r['event']['estimate']['evidence']]
    later = [e for e in informative if e['future']]
    times = [r['ms'] for r in events]
    return dict(paths=len(rows),episodes=len({r['group'] for r in rows}),
                reopenings=sum(r['reopened'] for r in rows),triggered=len(events),
                supported=sum(r['values'] is not None for r in events),
                with_evidence=len(informative),current_correct=sum(
                    (e['estimate']['p1']>.5)==e['current'] for e in informative),
                future_n=sum(len(e['future']) for e in later),
                future_correct=sum((e['estimate']['p1']>.5)==d for e in later for d in e['future']),
                predictions=sum(r['predictions'] for r in rows),
                timing_ms=dict(n=len(times),p95=float(np.percentile(times,95)),peak=max(times)) if times else {},
                **{m:metrics(rows,m) for m in ('reopen','stop',*modes)})


def load_rows():
    files,sets = {},{'train':[],**{p:[] for p in PROFILES}}
    for task in tasks():
        source = path_for(task)
        path = OUT/('eval-'+source.name)
        ref,actual = read(source),read(path)
        if (ref['config']!=CONFIG or ref['reopen']!=digest(REOPEN) or
                actual['source']!=digest(source) or actual['frozen']!=digest(FROZEN)):
            raise ValueError('Stale paired evaluation')
        files[path.name] = digest(path)
        results = {(a['group'],a['start'],a['delay']):a for a in actual['results']}
        for r in ref['rows']:
            if r['event']:
                result = results.pop((r['group'],r['start'],r['delay']))
                r.update({k:result[k] for k in ('scores','values','pair','ms')})
                if result['blocked']!=blocked(r,MAIN):
                    raise ValueError('Different main decision')
            sets['train' if isinstance(task[0],int) else task[1]].append(r)
        if results:
            raise ValueError('Extra decisions')
    ids = lambda rows:{(r['group'],r['start'],r['delay']) for r in rows}
    if (len(ids(sets['train']))!=56 or len(sets['train'])!=56 or any(len(sets[p])!=80 or
            len(ids(sets[p]))!=80 or ids(sets[p])!=ids(sets['fixed']) for p in PROFILES)):
        raise ValueError('Unpaired paths')
    return files,sets


def held_stats(rows,mode):
    out = []
    for d in (0,1):
        scored = [r for r in rows if r['values'][mode] is not None]
        out.append(dict(n=len(rows),covered=len(scored),
            wins=sum(r['delta'][d]>0 for r in scored),
            kept=sum(r['delta'][d]>0 and r['values'][mode][d]>=0 for r in scored),
            losses=sum(r['delta'][d]<0 for r in scored),
            prevented=sum(r['delta'][d]<0 and r['values'][mode][d]<0 for r in scored)))
    return out


def main():
    plan = read(FROZEN)
    checks = read(OUT/'checks.json')
    expected = {(i,j,d,arm) for i,items in probes(plan) for j,d in items for arm in ('stop','wait')}
    if (checks['frozen']!=digest(FROZEN) or len(checks['rows'])!=len(expected)
            or {(r['i'],r['j'],r['lag'],r['arm']) for r in checks['rows']}!=expected):
        raise ValueError('Incomplete teacher audit')
    files,sets = load_rows()
    results = {}
    for name,rows in sets.items():
        s = summary(rows)
        s['by_initial'] = [summary([r for r in rows if r['delay']==d]) for d in (0,1)]
        s['events'] = [r for r in rows if r['event']]
        results[name] = s
        print(name,[(m,s[m]['complete'],s[m]['frames'],s[m]['saved'],s[m]['lost'])
                    for m in ('reopen','stop',*MODES)])
    held = {k:{m:held_stats([r for r in plan['held'] if test(r)],m)
               for m in ('augmented','original')} for k,test in (
                   ('active',lambda r:r['active']),('added',lambda r:r['source']=='turns'),
                   ('down_right',lambda r:r['moves']==[5,4]))}
    save(OUT/'report.json',dict(frozen=digest(FROZEN),files=files,main=MAIN,results=results,
        held=held,checks=len(expected),protocol='Paired exogenous schedules. Stop vetoes only '
        'reopened retries. All other decisions retained. Controls use verified branches.'))


if __name__=='__main__':
    main()
