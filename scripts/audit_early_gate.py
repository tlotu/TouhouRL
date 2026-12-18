"""Bound threshold-only gains on frozen gate scores without refitting."""
from collections import Counter, defaultdict

from scripts.report_early_gate import EXTERNAL, OUT, PRIMARY, change, digest, read, save


def frontier(events):
    # Equal scores necessarily receive the same decision.
    groups = defaultdict(Counter)
    for e in events:
        groups[e['scores'][PRIMARY]][e['delta']] += 1
    saved = lost = 0
    best = {0:0}
    for key in sorted(groups,reverse=True):
        saved += groups[key][1]
        lost += groups[key][-1]
        best[lost] = saved
    return best


def main():
    path = OUT/'report.json'
    data = read(path)
    rows = []
    for name in EXTERNAL:
        shard = OUT/f'eval-{name}.json'
        if digest(shard)!=data['files'][shard.name]:
            raise ValueError('Changed trajectories')
        rows.extend(read(shard)['paths'])
    events = data['diagnostics']['events']
    bound = frontier(events)
    profile = defaultdict(Counter)
    conflicts = defaultdict(list)
    for r in rows:
        if not change(r):
            continue
        category = 'kept' if r['scores'][PRIMARY]>0 else 'blocked'
        profile[category][r['delay'],change(r)] += 1
        conflicts[tuple(r['event']['inputs'])].append(dict(
            **{k:r[k] for k in ('source','episode','start','delay','proposal')},delta=change(r)))
    mixed = [v for v in conflicts.values() if len({t['delta'] for t in v})>1]
    by_delay = {k:[dict(rescues=v[d,1],losses=v[d,-1]) for d in (0,1)] for k,v in profile.items()}
    baseline = data['results']['external']['base']['complete']
    ceiling = baseline+max(n-k for k,n in bound.items())
    print(bound,ceiling,by_delay)
    save(OUT/'threshold-audit.json',dict(report=digest(path),max_rescued_by_losses=bound,
         max_completions=ceiling,by_delay=by_delay,conflicts=mixed,
         protocol='Hindsight bounds only. No threshold chosen on these trajectories.'))


if __name__=='__main__':
    main()
