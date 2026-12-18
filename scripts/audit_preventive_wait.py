"""Diagnose missed recoveries and limits of threshold changes without retuning."""
from collections import Counter

from scripts.report_preventive_wait import EXTERNAL, MAIN, OUT, digest, read, save, waiting


def audit(events,arm):
    scored = [r for r in events if r['scores'][arm] is not None]
    cuts = {r['scores'][arm] for r in scored}
    frontier = []
    for cut in [None,*sorted(cuts,reverse=True)]:
        subset = [r for r in scored if cut is not None and r['scores'][arm]>=cut]
        frontier.append(dict(admissions=len(subset),
            recovered=sum(r['prior_change']==1 and r['wait_delta']==1 for r in subset),
            reopened=sum(r['prior_change']==-1 and r['wait_delta']==-1 for r in subset),
            lost=sum(r['wait_delta']==-1 for r in subset),net=sum(r['wait_delta'] for r in subset)))
    return dict(max_recovered_preserving_six=max(t['recovered'] for t in frontier if not t['reopened']),
                max_recovered_without_loss=max(t['recovered'] for t in frontier if not t['lost']),
                max_net=max(t['net'] for t in frontier),frontier=frontier)


def main():
    path = OUT/'report.json'
    data = read(path)
    events = data['rejected']
    if sum(e['prior_change']==-1 for e in events)!=6:
        raise ValueError('Changed protection reference')
    groups = Counter()
    calls = Counter()
    for name in EXTERNAL:
        shard = OUT/f'eval-{name}.json'
        if data['files'][shard.name]!=digest(shard):
            raise ValueError('Changed replay')
        for r in read(shard)['paths']:
            active = waiting(r,MAIN)
            groups[r['group']] += int(active)*((r['wait']['outcome']=='trace_end')-
                                              (r['stop']['outcome']=='trace_end'))
            if r['rejected']:
                pos = (r['proposal']['frame']-r['start'])//4
                later = ((r['next']['frame']-r['proposal']['frame'])//4 if r['next']
                         else r['stop']['decisions']-pos-1)
                calls['wait'] += later
                calls[MAIN] += later*int(active)
    result = dict(report=digest(path),groups=Counter(groups.values()),additional_predictions=calls,
                  recoverable=sum(e['prior_change']==1 and e['wait_delta']==1 for e in events),
                  first=audit(events,'first'),next=audit(events,'next'),
                  note='Hindsight limits on the fixed first and next scores. No deployment cut chosen.')
    print(result['groups'],calls,result['recoverable'],result['first']['max_recovered_preserving_six'])
    save(OUT/'diagnosis.json',result)


if __name__=='__main__':
    main()
