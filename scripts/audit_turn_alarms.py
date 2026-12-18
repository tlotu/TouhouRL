"""Refit with early alarm probes and compare only previously verified branches."""
from collections import Counter

from scripts.collect_alarm_turns import EXTRA, GRID
from scripts.distill_turn_returns import (
    FROZEN, MAIN, OUT, decisions, digest, examples, heads, read, save, stats, training,
)
from scripts.report_turn_returns import load_rows, summary


def main():
    old,added,keys,_ = training()
    probes,files,counts = [],{},Counter()
    for i,g in enumerate(keys):
        path = EXTRA/f'alarms-{i}.json'
        d = read(path)
        if d['grid']!=GRID or d['parent']!=digest(FROZEN) or d['group']!=g:
            raise ValueError('Changed alarm probe')
        counts.update(d['counts'])
        files[path.name] = digest(path)
        probes.extend(d['rows'])
    sample = examples(old+added+probes)
    frozen = read(FROZEN)
    models = {k:dict(augmented=heads(sample,k),original=frozen['models'][k]['original'])
              for k in [*keys,'pooled']}
    plan = EXTRA/'frozen.json'
    save(plan,dict(parent=digest(FROZEN),files=files,models=models,counts=counts,
                   stats=stats(probes),early=stats([r for r in probes if r['retry']['frame']<=348]),
                   protocol='Exploratory training-only alarm supplement. Unchanged regression and cutoff.'))
    _,sets = load_rows()
    results = {}
    for name,rows in sets.items():
        for r in rows:
            if r['event']:
                key = r['group'] if name=='train' else 'pooled'
                r.update(decisions(models[key],r['event']))
        s = results[name] = summary(rows)
        s.pop('timing_ms')
        s['events'] = [r for r in rows if r['event']]
        print(name,s[MAIN])
    fixed,persistent = [next(r for r in results[p]['events'] if 'motion-live' in r['source']
                             and r['episode']==2 and r['start']==0 and r['event']['current']==1)
                        for p in ('fixed','persistent')]
    same = all(fixed['event'][k]==persistent['event'][k] for k in ('retry','obs','estimate','moves'))
    save(EXTRA/'report.json',dict(frozen=digest(plan),baseline=digest(OUT/'report.json'),
        results=results,same_inputs=same,protocol='No selection using external labels. '
        'Differences between streams use the same observed features and estimates.'))
    print(counts,stats(probes),stats([r for r in probes if r['retry']['frame']<=348]),same)


if __name__=='__main__':
    main()
