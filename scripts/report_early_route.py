"""Separate timing errors from direction errors and summarize replay outcomes."""
from collections import Counter

from scripts.evaluate_early_route import EXTERNAL, GROUPS, HISTORICAL, PLAN, ROOT, complete, digest, read, save


def metrics(rows,arm,threshold):
    visits = [v for r in rows for v in r['visits']]
    alarms = [v for v in visits if v['score']>=threshold]
    fired = [r for r in rows if r[arm]['trigger']]
    hits = [r for r in fired if r[arm]['trigger']['imminent']]
    losses = [r for r in rows if complete(r['base']) and not complete(r[arm])]
    gains = [r[arm]['end']-r['base']['end'] for r in rows]
    return dict(complete=sum(complete(r[arm]) for r in rows),
                rescued=sum(complete(r[arm]) and not complete(r['base']) for r in rows),
                lost=len(losses), frames=sum(r[arm]['frames'] for r in rows), gain=sum(gains),
                longer=sum(g>0 for g in gains), shorter=sum(g<0 for g in gains),
                blocked=sum(r[arm]['outcome']=='no_verified_route' for r in rows),
                collisions=sum(r[arm]['outcome']=='collision' for r in rows),
                margin_contacts=sum(r[arm]['margin_contact'] is not None for r in rows),
                decisions=sum(r[arm]['decisions'] for r in rows),
                peak=max(r[arm]['peak'] for r in rows),
                avg_edges=sum(r[arm]['edges'] for r in rows)/sum(r[arm]['decisions'] for r in rows),
                alarms=len(alarms), correct=sum(v['imminent'] for v in alarms),
                fired=len(fired), first_hits=len(hits),
                changed=sum(r[arm]['trigger']['original']!=r[arm]['trigger']['executed'] for r in fired),
                rejected=sum(r[arm]['trigger']['action']!=r[arm]['trigger']['executed'] for r in fired),
                same_request_different_path=sum(r[arm]['trigger']['original']==r[arm]['trigger']['executed']
                                                and r[arm]['actions']!=r['base']['actions'] for r in fired),
                terminal_attempts=sum(r[arm]['terminal_attempt'] for r in rows),
                successful_path_alarms=sum(complete(r['base']) for r in fired),
                first_hit_rescues=sum(complete(r[arm]) for r in hits))


def summarize(rows,plan):
    visits = [v for r in rows for v in r['visits']]
    base = dict(complete=sum(complete(r['base']) for r in rows),
                frames=sum(r['base']['frames'] for r in rows),decisions=sum(r['base']['decisions'] for r in rows),
                peak=max(r['base']['peak'] for r in rows),
                avg_edges=sum(r['base']['edges'] for r in rows)/sum(r['base']['decisions'] for r in rows),
                margin_contacts=sum(r['base']['margin_contact'] is not None for r in rows),
                collisions=sum(r['base']['outcome']=='collision' for r in rows))
    return dict(episodes=len({r['group'] for r in rows}),paths=len(rows),base=base,
                eligible=len(visits),imminent=sum(v['imminent'] for v in visits),
                **{a:metrics(rows,a,t) for a,t in plan['thresholds'].items()})


def diagnostic(rows,plan):
    controls = {(r['group'],r['start'],r['delay']):r for r in rows}
    counts = Counter()
    leads = Counter()
    verified = set()
    for i in range(GROUPS):
        data = read(ROOT/f'verified-{i}.json')
        if data['plan']!=digest(PLAN):
            raise ValueError('Verification input differs')
        for result in data['results']:
            verified.add((result['group'],result['start'],result['delay']))
        cohort = read(ROOT/f'labels-{i}.json')
        for p in cohort['paths']:
            key = cohort['group'],p['start'],p['delay']
            r = controls[key]
            wins = []
            for v,d in zip(p['visits'],r['visits'],strict=True):
                if v['frame']!=d['frame'] or d['imminent']!=v['imminent']:
                    raise ValueError('Different timing targets')
                counts['branches']+=len(v['offers'])
                winners = [a for a in v['offers'] if complete(a)]
                if winners:
                    wins.append((d,winners))
            if not wins:
                continue
            counts['possible']+=1
            leads[p['end']-wins[-1][0]['frame']]+=1
            counts['original_pair']+=any(t['rank']<=2 for d,w in wins for t in w)
            counts['student_direction_at_best_time']+=any(t['action']==d['action'] for d,w in wins for t in w)
            for arm in plan['thresholds']:
                event = r[arm]['trigger']
                counts[arm+'_timing_with_best_direction']+=bool(event and any(
                    d['frame']==event['frame'] for d,w in wins))
    expected = {(r['group'],r['start'],r['delay']) for r in plan['coverage']
                if r['best']['5'] and complete(r['best']['5'])}
    if verified!=expected or len(verified)!=counts['possible']:
        raise ValueError('Incomplete teacher verification')
    return dict(**counts,verified=len(verified),latest_lead=leads)


def main():
    plan = read(PLAN)
    sources,shards = {},{}
    for name in [*range(GROUPS),*EXTERNAL]:
        path = ROOT/f'eval-{name}.json'
        data = read(path)
        if data['plan']!=digest(PLAN):
            raise ValueError('Changed policy')
        sources[path.name] = digest(path)
        shards[name] = data['paths']
    training = [r for i in range(GROUPS) for r in shards[i]]
    history = [r for k in HISTORICAL for r in shards[k]]
    cohorts = dict(train=training,history=history,previous=shards['previous'],recent=shards['recent'])
    combined = history+shards['previous']+shards['recent']
    all_rows = training+combined
    if (list(map(len,cohorts.values()))!=[56,56,12,12] or len({r['group'] for r in all_rows})!=35
            or len({(r['group'],r['start'],r['delay']) for r in all_rows})!=136):
        raise ValueError('Incorrect split or duplicated episode')
    cohorts['external'] = combined
    results = {}
    for name,rows in cohorts.items():
        result = summarize(rows,plan)
        print(name,result['base']['complete'],[(a,result[a]['rescued'],result[a]['lost'],result[a]['gain'])
                                             for a in plan['thresholds']])
        results[name] = dict(**result,by_delay=[summarize([r for r in rows if r['delay']==d],plan) for d in (0,1)])
    diag = diagnostic(training,plan)
    print(diag)
    save(ROOT/'report.json',dict(plan=digest(PLAN),sources=sources,teacher=diag,results=results))


if __name__=='__main__':
    main()
