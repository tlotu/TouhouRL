"""Compare paired clearance-constrained and unconstrained first-stage models."""
import argparse
from collections import Counter

import numpy as np
import torch

from scripts.balance_pair_supervision import GROUPS, TRAIN, replay_episodes
from scripts.check_fixed_pair_labels import fit_fold
from scripts.distill_pair_heads import FROZEN
from scripts.distill_right_guard import PLAN, compare, guarded
from scripts.label_fixed_pair_delays import OUT, digest, load_nets, load_worker, read, save
from scripts.label_gap_candidates import RULES, bin_name


REFERENCE = OUT/'right-guard-summary.json'
MODELS = OUT/'gap-frozen.json'
ARMS = {rule+'_'+suffix:rule for rule in RULES for suffix in ('free','bounded')}
GAP = 3


def ridge(x,y,groups,test,bounded):
    coef,bias = fit_fold(x,y,groups,test)
    active = coef[GAP]<0
    if bounded and active.any():
        # Each delay is a separate strictly convex ridge regression with one bound.
        # If infeasible, minimize on the boundary, refitting all remaining terms.
        keep = np.arange(x.shape[1])!=GAP
        reduced,offset = fit_fold(x[:,keep],y,groups,test)
        coef[:,active] = np.insert(reduced[:,active],GAP,0.,axis=0)
        bias[active] = offset[active]
    if bounded and np.any(coef[GAP]<0):
        raise ValueError('Infeasible bound')
    return dict(coef=coef.tolist(),intercept=bias.tolist())


def training():
    guard = read(PLAN)
    if digest(FROZEN)!=guard['frozen'] or digest(PLAN)!=read(REFERENCE)['frozen']:
        raise ValueError('Original model differs')
    expected = Counter(r['group'] for r in read(TRAIN)['paths'])
    sources,rows = {},[]
    for path in sorted(OUT.glob('gap-labels-*.json')):
        ep = read(path)
        key = ep['group']
        if ep['guard']!=digest(PLAN) or ep['paths']!=expected.pop(key):
            raise ValueError('Unexpected episode')
        sources[path.name] = digest(path)
        for i,r in enumerate(ep['rows']):
            if bin_name(r['x'][GAP])!=r['bucket']:
                raise ValueError('Wrong clearance stratum')
            for rule in RULES:
                if r['gains'][rule]!=[t['right']['end']-t[rule]['end'] for t in r['trials']]:
                    raise ValueError('Incorrect label')
            rows.append(dict(group=key,source=ep['source'],episode=ep['episode'],index=i,
                             **{k:r[k] for k in ('frame','original','x','gains','labels','bucket')}))
    if expected or len(sources)!=14 or sum(r['original'] for r in rows)!=25:
        raise ValueError('Incomplete training coverage')
    return rows,sources


def freeze():
    rows,sources = training()
    x = np.array([r['x'] for r in rows])
    groups = np.array([r['group'] for r in rows])
    models,counts = {},{}
    for arm,rule in ARMS.items():
        y = np.sign([r['gains'][rule] for r in rows])
        bounded = arm.endswith('_bounded')
        models[arm] = ridge(x,y,groups,np.zeros(len(x),dtype=bool),bounded)
        for group in sorted(set(groups)):
            test = groups==group
            model = ridge(x,y,groups,test,bounded)
            for i in np.flatnonzero(test):
                values = x[i] @ np.array(model['coef']) + model['intercept']
                rows[i][arm] = dict(scores=values.tolist(),allow=bool(min(values)>0))
        counts[arm] = {}
        for name,subset in [('all',rows),('original',[r for r in rows if r['original']])]:
            counts[arm][name] = dict(total=Counter(r['labels'][rule] for r in subset),
                                     allowed=Counter(r['labels'][rule] for r in subset if r[arm]['allow']))
        print(arm,models[arm]['coef'][GAP],counts[arm])
    bins = Counter(r['bucket'] for r in rows)
    transitions = Counter(r['labels']['handoff']+'->'+r['labels']['retry'] for r in rows)
    print(bins,transitions)
    save(MODELS,dict(heads=digest(FROZEN),guard=digest(PLAN),reference=digest(REFERENCE),sources=sources,
                     models=models,checks=rows,counts=counts,bins=bins,transitions=transitions,
                     protocol='Unit ridge, equal episode weight, per-delay signs. Bound direct gap terms at zero.'))


def evaluate(name,part,cross=False):
    frozen,plan = read(MODELS),read(FROZEN)
    if frozen['reference']!=digest(REFERENCE) or digest(FROZEN)!=frozen['heads'] or plan['limit']!=2:
        raise ValueError('Model or evaluation archive changed')
    prior = {(r['fingerprint'],r['start'],r['delay']):r for r in read(REFERENCE)['paths']}
    worker,parent = load_worker(),load_nets()['parent']
    model = plan['students']['heads']
    rows = []
    for index,(ep,key,cases) in enumerate(replay_episodes(name,plan)):
        if index%2!=part:
            continue
        for case in cases:
            old = prior[key,case['start'],case['delay']]
            if old['parent']!=case['parent']:
                raise ValueError('Parent trajectory changed')
            row = {k:old[k] for k in ('fingerprint','source','episode','start','delay','parent','heads',
                                      'labels','block','reject','retry','handoff')}
            row['audit'] = {}
            original = old['original']
            for arm,rule in ARMS.items():
                if cross:
                    if rule!='handoff':
                        continue
                    rule = 'retry'
                student = frozen['models'][arm]
                other = ARMS[arm]+'_free'
                if not original or original[0]['action']!=3:
                    result = dict(result=old['heads'],changes=original,attempts=[])
                elif arm!=other and student==frozen['models'][other]:
                    result = row['audit'][other]
                else:
                    result = guarded(ep,case,worker,parent,model,student,rule)
                    first = result['attempts'][0]
                    if first['frame']!=original[0]['frame'] or first['scores']!=original[0]['scores']:
                        raise ValueError('First proposal mismatch')
                    reference = 'heads' if first['allow'] else 'reject' if rule=='handoff' else None
                    if reference and result['result']!=old[reference]:
                        raise ValueError('Fixed continuation mismatch')
                    if not any(t['allow'] for t in result['attempts']) and rule=='retry' and result['result']!=old['block']:
                        raise ValueError('Blocked trajectory mismatch')
                row[arm] = result['result']
                row['audit'][arm] = result
            rows.append(row)
        print(name,part,ep.number,len(rows),flush=True)
    prefix = 'gap-cross' if cross else 'gap'
    if cross:
        for row in rows:
            for suffix in ('free','bounded'):
                row['cross_'+suffix] = row.pop('handoff_'+suffix)
                row['audit']['cross_'+suffix] = row['audit'].pop('handoff_'+suffix)
    save(OUT/f'{prefix}-{name}-{part}.json',dict(frozen=digest(MODELS),paths=rows))

def totals(rows):
    metrics = {}
    for arm in ('parent','heads','labels','retry','block','handoff','reject',*ARMS):
        metrics[arm] = dict(complete=sum(r[arm]['outcome']=='trace_end' for r in rows),
                            frames=sum(r[arm]['frames'] for r in rows),decisions=sum(r[arm]['decisions'] for r in rows),
                            vs_parent=compare(rows,arm,'parent'))
        if arm in ARMS:
            rule = ARMS[arm]
            attempts = [r['audit'][arm]['attempts'] for r in rows if r['audit'][arm]['attempts']]
            metrics[arm].update(vs_previous=compare(rows,arm,rule),
                                vs_free=compare(rows,arm,rule+'_free'),
                                vs_blocked=compare(rows,arm,'block' if rule=='retry' else 'reject'),
                                first_allowed=sum(int(a[0]['allow']) for a in attempts),
                                later_allowed=sum(int(any(t['allow'] for t in a[1:])) for a in attempts))
    return metrics


def report():
    rows = []
    for name in GROUPS:
        for part in (0,1):
            data = read(OUT/f'gap-{name}-{part}.json')
            if data['frozen']!=digest(MODELS):
                raise ValueError('Mixed shards')
            rows.extend(data['paths'])
    def keys(paths):
        return sorted((p['fingerprint'],p['start'],p['delay']) for p in paths)
    if len(rows)!=56 or keys(rows)!=keys(read(REFERENCE)['paths']):
        raise ValueError('Incomplete paths')
    save(OUT/'gap-summary.json',dict(frozen=digest(MODELS),totals=totals(rows),
         by_delay=[totals([r for r in rows if r['delay']==d]) for d in (0,1)],paths=rows))
    for name,m in totals(rows).items():
        print(name,m)


def contrast():
    source = OUT/'gap-summary.json'
    data = read(source)
    if data['frozen']!=digest(MODELS):
        raise ValueError('Primary comparison changed')
    def key(r):
        return r['fingerprint'],r['start'],r['delay']
    primary = {key(r):r for r in data['paths']}
    rows = []
    for name in GROUPS:
        for part in (0,1):
            shard = read(OUT/f'gap-cross-{name}-{part}.json')
            if shard['frozen']!=digest(MODELS):
                raise ValueError('Model changed')
            for r in shard['paths']:
                ref = primary.pop(key(r))
                if ref['parent']!=r['parent'] or ref['retry']!=r['retry']:
                    raise ValueError('Control differs')
                for arm in ('retry_free','retry_bounded'):
                    r[arm] = ref[arm]
                rows.append(r)
    if primary:
        raise ValueError('Missing reference paths')

    def contrasts(subset):
        result = {}
        for arm,base in [('cross_free','retry'),('cross_bounded','cross_free'),
                         ('retry_free','cross_free'),('retry_bounded','cross_bounded')]:
            result[arm] = dict(base=base,complete=sum(r[arm]['outcome']=='trace_end' for r in subset),
                               frames=sum(r[arm]['frames'] for r in subset),**compare(subset,arm,base))
        return result

    print(contrasts(rows))
    save(OUT/'gap-contrast.json',dict(reference=digest(source),totals=contrasts(rows),
         by_delay=[contrasts([r for r in rows if r['delay']==d]) for d in (0,1)],paths=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze',*GROUPS,'report','contrast'])
    parser.add_argument('--cross',action='store_true',help='Use the handoff targets with the retry rule.')
    parser.add_argument('part',type=int,choices=[0,1],nargs='?',default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=='freeze':
        freeze()
    elif args.stage=='report':
        report()
    elif args.stage=='contrast':
        contrast()
    else:
        evaluate(args.stage,args.part,args.cross)
