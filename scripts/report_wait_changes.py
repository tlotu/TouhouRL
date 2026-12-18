"""Compare original and joint retry scores on the same whole-path branches."""
from collections import Counter

import numpy as np

from scripts.audit_preventive_wait import audit
from scripts.collect_wait_changes import GROUPS, OUT, digest, read, save, shard_path, signed
from scripts.distill_wait_changes import FROZEN, MAIN, MODES, PHASES
from scripts.evaluate_wait_changes import EXTERNAL, REPORT, prior_paths
from scripts.report_preventive_wait import HISTORICAL, change, completed, metrics, waiting


ARMS = ('stop','wait','first','next',*MODES)


def verify_labels(plan,folder=OUT,n=GROUPS,phases=PHASES,source_for=shard_path):
    count = 0
    for i in range(n):
        for phase in phases:
            source = source_for(i,phase)
            archive = read(folder/f'checked-{phase}-{i}.json')
            if digest(source)!=archive['source'] or archive['source']!=plan['files'][source.name]:
                raise ValueError('Changed checks')
            expected = {(idx,lag,role):t[role] for idx,s in enumerate(read(source)['states'])
                        for lag,t in enumerate(s['trials']) if signed(t)<0 for role in ('stop','wait')}
            for r in archive['results']:
                result = expected.pop((r['index'],r['delay'],r['arm']))
                if result['end']!=r['end'] or result['outcome']!=r['outcome'] or r['peak']>50:
                    raise ValueError('Different teacher replay')
                count += 1
            if expected:
                raise ValueError('Incomplete teacher checks')
    return count


def summary(rows,arms=ARMS):
    return {arm:metrics(rows,arm) for arm in arms}


def details(rows,main=MAIN):
    events,groups,ms = [],Counter(),[]
    for r in rows:
        diff = completed(r['wait'])-completed(r['stop'])
        groups[r['group']] += (int(waiting(r,main))-int(waiting(r,'first')))*diff
        if not r['rejected']:
            continue
        if r['next']:
            ms.append(r['ms'])
        events.append(dict(**{k:r[k] for k in ('source','episode','start','delay','scores','next','proposal')},
                           prior_change=change(r),wait_delta=diff,gain=r['wait']['end']-r['stop']['end']))
    return dict(events=events,episodes_vs_first=groups,threshold_bound=audit(events,main),
                head_ms=dict(count=len(ms),p95=float(np.percentile(ms,95)),peak=max(ms)),
                predictions=sum(r['predictions'] for r in rows))


def main(cross=False):
    frozen,primary,modes = FROZEN,MAIN,MODES
    if cross:
        from scripts import distill_cross_wait as low
        frozen,primary,modes = low.FROZEN,low.MAIN,low.MODES
    folder = frozen.parent
    arms = ('stop','wait','first','next',*modes)
    plan = read(frozen)
    if cross:
        if plan['previous']!=digest(FROZEN):
            raise ValueError('Changed joint reference')
        checked = verify_labels(plan,folder,low.N,['cross'],lambda i,p:low.shard(i))
        joint = read(OUT/'report.json')
        if joint['frozen']!=digest(FROZEN):
            raise ValueError('Stale joint report')
    else:
        checked = verify_labels(plan)
    files,shards = {},{}
    for name in [*range(GROUPS),*EXTERNAL]:
        path = folder/f'eval-{name}.json'
        data = read(path)
        if data['frozen']!=digest(frozen) or data['reference']!=digest(REPORT):
            raise ValueError('Mixed models')
        files[path.name] = digest(path)
        rows = shards[name] = []
        for old,r in zip(prior_paths(name),data['paths'],strict=True):
            if any(old[k]!=r[k] for k in ('group','start','delay')):
                raise ValueError('Changed path')
            old['scores'].update(r['scores'])
            old.update(ms=r['ms'],predictions=r['predictions'])
            if waiting(old,primary)!=r['tried'] or r['result']!=old['wait' if r['tried'] else 'stop']:
                raise ValueError('Wrong branch')
            rows.append(old)
    train = [r for i in range(GROUPS) for r in shards[i]]
    history = [r for name in HISTORICAL for r in shards[name]]
    external = history+shards['previous']+shards['recent']
    rows = train+external
    if (len(rows)!=136 or len({r['group'] for r in rows})!=35 or
            len({(r['group'],r['start'],r['delay']) for r in rows})!=136):
        raise ValueError('Incorrect coverage')
    ref = read(REPORT)['results']
    results = {}
    for name,batch in dict(train=train,history=history,previous=shards['previous'],
                           recent=shards['recent'],external=external).items():
        s = summary(batch,arms)
        if cross and s['joint']!=joint['results'][name]['joint']:
            raise ValueError('Changed joint outcomes')
        if any(s[k]!=ref[name][k] for k in ('stop','wait','first','next')):
            raise ValueError('Changed controls')
        print(name,[(a,s[a]['complete'],s[a]['recovered'],s[a]['protected'],s[a]['gain']) for a in arms])
        results[name] = dict(**s,by_delay=[summary([r for r in batch if r['delay']==d],arms) for d in (0,1)])
    held = {a:dict(beneficial_allowed=sum(t['scores'][a]>0 and t['sign']==1 for t in plan['held']),
                   harmful_blocked=sum(t['scores'][a]<=0 and t['sign']==-1 for t in plan['held'])) for a in modes}
    diagnostics = details(external,primary)
    if cross:
        diagnostics['recording_rates'] = {m:low.recording_rates(plan['held'],m) for m in modes}
        diagnostics['differences'] = []
        for r in external:
            a,b = waiting(r,'first'),waiting(r,primary)
            if a==b or not r['next']:
                continue
            old,new = [r['wait' if take else 'stop'] for take in (a,b)]
            diagnostics['differences'].append(dict(
                **{k:r[k] for k in ('source','episode','start','delay')},
                first_frame=r['proposal']['frame'],retry_frame=r['next']['frame'],admit=b,
                delta=completed(new)-completed(old),gain=new['end']-old['end'],prior_change=change(r)))
    save(folder/'report.json',dict(frozen=digest(frozen),files=files,results=results,held=held,
         checked=checked,diagnostics=diagnostics,primary=primary,
         protocol='Independent joint replay. Control heads choose between verified continuations. '
                  'The score threshold bound is retrospective only.'))


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cross',action='store_true')
    main(parser.parse_args().cross)
