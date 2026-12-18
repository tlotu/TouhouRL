"""Compute hindsight limits for frozen proposals. No external labels are used for fitting."""
import argparse
from collections import Counter, defaultdict

import torch

from scripts.audit_pair_timing import ARCHIVE, FIRST, FROZEN, OUT, path_key, resolve
from scripts.balance_pair_supervision import GROUPS, replay_episodes
from scripts.label_context_changes import endpoint
from scripts.label_fixed_pair_delays import digest, load_nets, load_worker, read, save
from scripts.trace_pair_timing import joint, trace


SUMMARY = OUT/'timing-summary.json'
CHOICES = ('stop','now','wait')
MODES = (*CHOICES,'legacy','legacy_stop','once','first_timing','second_optional','both_timing')


def complete(result):
    return int(result['outcome']=='trace_end')


def best(options):
    # A completion is already at the end of the trace. Prefer fewer changes on ties.
    return max(options,key=lambda r:(r['end'],complete(r),-len(r['changes'])))


def compact(result):
    return dict(**endpoint(result),changes=[{k:c[k] for k in ('frame','head','original','action')}
                                            for c in result['changes']])


def evaluate(tree,control):
    stop = resolve(tree,[])
    now = resolve(tree,[0,0])
    wait = resolve(tree,[1,0])
    if endpoint(stop)!=endpoint(control['parent']) or endpoint(now)!=endpoint(control['heads']):
        raise ValueError('Primary controls differ')
    reject = dict(**endpoint(control['reject']),changes=control['audit']['reject']['changes'])
    fixed,optional,flexible = [stop],[stop],[stop]
    for i,proposal in enumerate(tree[1]):
        take = resolve(tree,[i,0])
        fixed.append(take)
        optional.extend([take,resolve(tree,[i])])
        flexible.append(resolve(tree,[i]))
        for j in range(len(proposal['after'][1])):
            flexible.append(resolve(tree,[i,j]))
    results = dict(stop=stop,now=now,wait=wait,legacy=best([now,reject]),
                   legacy_stop=best([stop,now,reject]),once=best([stop,now,wait]),
                   first_timing=best(fixed),second_optional=best(optional),both_timing=best(flexible))
    if any(results[a]['end']>results[b]['end'] or complete(results[a])>complete(results[b])
           for a,b in zip(('stop','once','first_timing','second_optional'),
                          ('once','first_timing','second_optional','both_timing'))):
        raise ValueError('Non-nested bounds')
    return {k:compact(v) for k,v in results.items()}


def totals(rows):
    result = {}
    for k in MODES:
        delta = [complete(r[k])-complete(r['stop']) for r in rows]
        result[k] = dict(complete=sum(complete(r[k]) for r in rows),
                         frames=sum(r[k]['end']-r['start'] for r in rows),
                         rescued=delta.count(1),lost=delta.count(-1),
                         longer=sum(r[k]['end']>r['stop']['end'] for r in rows),
                         changes=Counter(len(r[k]['changes']) for r in rows))
    return result


def grouped(rows):
    # Require identical first choices at identical observed inputs, without delay or replay IDs.
    groups = defaultdict(list)
    for r in rows:
        x = r['root']
        key = (x['original'],*x['inputs']) if x else None
        groups[key].append(r)
    limits = dict(groups=len(groups),shared=sum(len(g)>1 for g in groups.values()))
    for field in ('complete','frames'):
        def value(r,k):
            return complete(r[k]) if field=='complete' else r[k]['end']-r['start']
        limits[field] = sum(max(sum(value(r,k) for r in group) for k in CHOICES) for group in groups.values())
    return limits


def report():
    reference = {path_key(r):r for r in read(ARCHIVE)['paths']}
    failures = {}
    for name in ('archive','development'):
        data = read(OUT/f'timing-failures-{name}.json')
        if data['archive']!=digest(ARCHIVE):
            raise ValueError('Diagnostic version mismatch')
        failures.update({path_key(r):r for r in data['paths']})
    if len(failures)!=4 or set(failures)!={k for k,r in reference.items() if joint(r)}:
        raise ValueError('Unexpected failure cohort')
    rows,files = [],{}
    for path in sorted(OUT.glob('timing-tree-*.json')):
        data = read(path)
        if (data['archive']!=digest(ARCHIVE) or data['heads']!=digest(FROZEN) or data['first']!=digest(FIRST)):
            raise ValueError('Tree version mismatch')
        files[path.name] = digest(path)
        for row in data['paths']:
            key = path_key(row)
            control = reference.pop(key)
            tree = row.pop('tree')
            row.update(evaluate(tree,control))
            row['joint'] = key in failures
            row['first_count'] = len(tree[1])
            row['second_count'] = sum(len(c['after'][1]) for c in tree[1])
            row['root'] = control['original'][0] if control['original'] else None
            row['first_only'] = compact(resolve(tree,[0]))
            row['reject'] = compact(dict(**endpoint(control['reject']),changes=control['audit']['reject']['changes']))
            if row['joint'] and endpoint(row['first_only'])!=endpoint(failures[key]['first_only']):
                raise ValueError('Joint failure replay differs')
            rows.append(row)
    if reference or len(rows)!=56 or len(files)!=15:
        raise ValueError('Unmatched paths')
    stats = totals(rows)
    ceiling = read(OUT/'gap-handoff-ceiling.json')['all_paths']
    if (stats['legacy']['complete']!=ceiling['best_complete'] or stats['legacy']['frames']!=ceiling['best_frames']):
        raise ValueError('Previous ceiling differs')
    summary = dict(archive=digest(ARCHIVE),files=files,totals=stats,shared_input=grouped(rows),
                   by_delay=[totals([r for r in rows if r['delay']==d]) for d in (0,1)],
                   schedules=sum(1+r['first_count']+r['second_count'] for r in rows),
                   protocol='Wait skips one proposal with budget intact. Timing modes can skip repeatedly. '
                            'Only frozen head proposals are eligible. Hindsight bounds, not a controller.',
                   paths=rows)
    save(SUMMARY,summary)
    print(summary['schedules'],summary['shared_input'])
    for k,v in stats.items():
        print(k,v)

def validate():
    summary = read(SUMMARY)
    checks = {}
    for path in sorted(OUT.glob('timing-verified-*.json')):
        data = read(path)
        if data['archive']!=summary['archive']:
            raise ValueError('Different replay version')
        for r in data['checked']:
            key = tuple(r['key'])
            if key in checks:
                raise ValueError('Repeated verification')
            checks[key] = {tuple(s['frames']):endpoint(s) for s in r['schedules']}
    rows = summary['paths']
    count = sum(map(len,checks.values()))
    for r in rows:
        verified = checks.pop(path_key(r))
        for arm in (*CHOICES,'once','first_timing','second_optional','both_timing'):
            schedule = tuple(c['frame'] for c in r[arm]['changes'])
            if verified[schedule]!=endpoint(r[arm]):
                raise ValueError('Verification mismatch')
    if checks:
        raise ValueError('Unknown paths')
    pairs = {}
    for arm in ('now','wait'):
        winners = [best([r['stop'],r[arm]]) for r in rows]
        pairs[arm] = dict(complete=sum(map(complete,winners)),
                          frames=sum(w['end']-r['start'] for w,r in zip(winners,rows,strict=True)))
    ties = Counter('+'.join(k for k in CHOICES if r[k]['end']==r['once']['end']) for r in rows)
    print(len(rows),count,pairs,ties)
    save(OUT/'timing-validation.json',dict(summary=digest(SUMMARY),paths=len(rows),
         verified_schedules=count,paired_with_stop=pairs,first_best=ties))


def verify(name,part=None):
    # Replay the winning schedules independently, with the ordinary step loop.
    plan = read(FROZEN)
    worker,parent = load_worker(),load_nets()['parent']
    reference = {path_key(r):r for r in read(ARCHIVE)['paths']}
    checked = []
    for i,(ep,key,cases) in enumerate(replay_episodes(name,plan)):
        if part is not None and part!=i:
            continue
        path = OUT/f'timing-tree-{name}-{i}.json'
        if not path.exists():
            raise ValueError('Missing tree')
        controls = {path_key(r):r['tree'] for r in read(path)['paths']}
        for case in cases:
            k = (key,case['start'],case['delay'])
            tree = controls.pop(k)
            result = evaluate(tree,reference[k])
            verified = {}
            for arm in ('stop','now','wait','first_timing','second_optional','both_timing'):
                schedule = tuple(c['frame'] for c in result[arm]['changes'])
                if schedule in verified:
                    if verified[schedule]!=endpoint(result[arm]):
                        raise ValueError('Conflicting outcome')
                    continue
                after,changes = tree,[]
                for frame in schedule:
                    change, = [c for c in after[1] if c['frame']==frame]
                    changes.append({k:v for k,v in change.items() if k!='after'})
                    after = change['after']
                direct = trace(ep,case,worker,parent,plan['students']['heads'],changes)
                if endpoint(direct)!=endpoint(result[arm]):
                    raise ValueError('Independent verification failed')
                verified[schedule] = endpoint(direct)
            checked.append(dict(key=k,schedules=[dict(frames=list(s),**r) for s,r in verified.items()]))
        print(name,i,len(checked),flush=True)
    print('verified',len(checked),flush=True)
    if not checked:
        raise ValueError('No trajectories checked')
    label = name if part is None else f'{name}-{part}'
    save(OUT/f'timing-verified-{label}.json',dict(archive=digest(ARCHIVE),checked=checked))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['report','validate',*GROUPS])
    parser.add_argument('part',type=int,nargs='?')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=='report':
        report()
    elif args.stage=='validate':
        validate()
    else:
        verify(args.stage,args.part)
