"""Distill a single wait-or-stop decision at the first or the next proposal."""
import argparse
from collections import Counter, defaultdict

import numpy as np
import torch

from scripts.audit_pair_timing import FROZEN, OUT, path_key
from scripts.balance_pair_supervision import GROUPS, TRAIN, replay_episodes
from scripts.compare_verified_order import safer_choice
from scripts.distill_pair_heads import consume, selector
from scripts.distill_right_guard import PLAN
from scripts.label_context_changes import endpoint
from scripts.label_fixed_pair_delays import digest, load_nets, load_worker, read, save
from scripts.report_pair_timing import SUMMARY, complete
from scripts.validate_pair_context import replay


MODEL = OUT/'wait-stop-frozen.json'
ARMS = ('first_safe','first_equal','next_safe','next_equal')
PRIMARY = 'first_safe'
PARTS = 3


def features(event):
    # Use only quantities available at the proposal, aligned to the proposed action.
    direction = 1 if event['action']==3 else -1
    current = np.array([direction, *(direction*v for v in event['inputs'][:3]),
                        *(direction*v for v in event['scores'])],dtype=float)
    return np.concatenate((event['previous'],current)) if 'previous' in event else current


def paired(first,event):
    return None if event is None else dict(event,previous=features(first).tolist())


def fit(roots,arm):
    samples = []
    for root in roots:
        for trial in root['trials']:
            gain = trial['gain']
            label = trial['completed'] or np.sign(gain)
            if not label:
                continue
            event = root['proposal'] if arm.startswith('first') else trial['next']
            if arm.startswith('history'):
                event = paired(root['proposal'],event)
            if event is None:
                raise ValueError('Non-tie without another proposal')
            samples.append((root['group'],features(event),label,trial['completed']))
    x = np.stack([s[1] for s in samples])
    y = np.array([s[2] for s in samples])
    counts = Counter(s[0] for s in samples)
    w = np.array([(2 if result else 1)/counts[g] for g,_,_,result in samples])
    for sign in (-1,1):
        mask = y==sign
        if not mask.any():
            raise ValueError('One-sided supervision')
        w[mask] /= 2*w[mask].sum()
    if arm.endswith('safe'):
        w *= [2 if s[3]<0 else 1 for s in samples]
    w /= w.sum()
    mean = w @ x
    scale = np.sqrt(w @ (x-mean)**2)
    scale[scale<=1e-8] = 1.
    z = (x-mean)/scale
    a = z.T*w
    coef = np.linalg.solve(a @ z + np.eye(x.shape[1]),a @ (y-w @ y))/scale
    return dict(coef=coef.tolist(),bias=float(w @ y-mean @ coef),samples=len(samples),
                groups=len(counts),positive_mass=float(w[y>0].sum()))


def score(model,event):
    return float(features(event) @ model['coef']+model['bias'])


def decide(model,event):
    if event is None:
        return dict(value=None,choice='stop')
    value = score(model,event)
    return dict(value=value,choice='wait' if value>0 else 'stop')


def condition(row,decisions):
    row['gates'] = decisions
    for arm,gate in decisions.items():
        row[arm] = row[gate['choice']]


def metrics(rows,arms=ARMS):
    result = {}
    for arm in ('stop','now','wait',*arms):
        rescue = sum(complete(r[arm]) and not complete(r['stop']) for r in rows)
        lost = sum(complete(r['stop']) and not complete(r[arm]) for r in rows)
        result[arm] = dict(complete=sum(complete(r[arm]) for r in rows),
                           frames=sum(r[arm]['end']-r['start'] for r in rows),
                           rescued=rescue,lost=lost)
        if arm in arms:
            result[arm].update(waits=sum(r['gates'][arm]['choice']=='wait' for r in rows),
                               protected=sum(complete(r['stop']) and not complete(r['wait']) and complete(r[arm])
                                             for r in rows))
    return result


def freeze():
    guard = read(PLAN)
    labels,roots,paths = {},[],[]
    expected = {(p['group'],p['start'],p['delay']) for p in read(TRAIN)['paths']}
    for path in sorted(OUT.glob('wait-stop-labels-*.json')):
        ep = read(path)
        if ep['heads']!=digest(FROZEN) or ep['archive'] not in guard['sources'].values():
            raise ValueError('Changed training reference')
        labels[path.name] = digest(path)
        key = ep['group']
        for r in ep['roots']:
            roots.append(dict(group=key,**r))
        for p in ep['paths']:
            expected.remove((key,p['start'],p['delay']))
            root = ep['roots'][p['root']] if p['root'] is not None else None
            paths.append(dict(**p,source=ep['source'],episode=ep['episode'],fingerprint=key,
                              first=root['proposal'] if root else None,
                              next=root['trials'][p['delay']]['next'] if root else None))
    if expected or len(labels)!=14 or len(paths)!=56 or len({p['fingerprint'] for p in paths})!=14:
        raise ValueError('Training coverage differs')
    for key in sorted({p['fingerprint'] for p in paths}):
        train = [r for r in roots if r['group']!=key]
        models = {arm:fit(train,arm) for arm in ARMS}
        for p in paths:
            if p['fingerprint']==key:
                condition(p,{a:decide(m,p[a.split('_')[0]]) for a,m in models.items()})
    models = {arm:fit(roots,arm) for arm in ARMS}
    counts = Counter('wait' if t['gain']>0 else 'stop' if t['gain']<0 else 'tie' for r in roots for t in r['trials'])
    print(len(roots),counts,metrics(paths))
    save(MODEL,dict(heads=digest(FROZEN),reference=digest(SUMMARY),labels=labels,models=models,
                    primary=PRIMARY,counts=counts,held_out=metrics(paths),checks=paths,
                    protocol='One decision, signed outcomes, omit ties, episode weights, double completion changes, '
                             'balance signs, then double losses of completed paths in safe arms. Unit ridge.'))


def gate_class(heads,arm,model,events):
    class Gate(selector(heads)):
        skipped = False
        previous = None

        def _select(self,geometry,details):
            action = super()._select(geometry,details)
            if self.stage or not details.get('changed'):
                return action
            original = safer_choice(geometry)
            event = dict(frame=self.frame,inputs=details['context'],scores=details['scores'],
                         original=original,action=action)
            if arm.startswith('history'):
                if self.skipped:
                    event['previous'] = self.previous
                else:
                    self.previous = features(event).tolist()
            if (not self.skipped and arm.startswith('first')) or (self.skipped and not arm.startswith('first')):
                events.append(dict(**decide(model,event),event=event))
                if events[-1]['choice']=='stop':
                    self.coef = None
                    details.update(changed=False,proposed=original)
                    return original
            if not self.skipped:
                self.skipped = True
                details.update(changed=False,proposed=original)
                return original
            return action
    return Gate

def evaluate(name,part):
    frozen,plan = read(MODEL),read(FROZEN)
    if frozen['heads']!=digest(FROZEN) or frozen['reference']!=digest(SUMMARY) or plan['limit']!=2:
        raise ValueError('Model or baseline differs')
    ref = read(SUMMARY)
    old = {path_key(r):r for r in ref['paths']}
    worker,parent = load_worker(),load_nets()['parent']
    rows = []
    for i,(ep,key,cases) in enumerate(replay_episodes(name,plan)):
        if i%PARTS!=part:
            continue
        archive = OUT/f'timing-tree-{name}-{i}.json'
        if digest(archive)!=ref['files'][archive.name]:
            raise ValueError('Tree reference differs')
        trees = {path_key(r):r['tree'] for r in read(archive)['paths']}
        for case in cases:
            ident = (key,case['start'],case['delay'])
            original = old[ident]
            if endpoint(case['parent'])!=endpoint(original['stop']):
                raise ValueError('Stop reference differs')
            row = {k:original[k] for k in ('fingerprint','source','episode','start','delay','stop','wait','now')}
            offers = trees[ident][1]
            events = dict(first=offers[0] if offers else None,next=offers[1] if len(offers)>1 else None)
            condition(row,{a:decide(m,events[a.split('_')[0]]) for a,m in frozen['models'].items()})
            row['audit'] = {}
            # Independently replay the two safety-weighted models. The equal-cost controls
            # select between the same two verified, immutable suffixes.
            for arm in ('first_safe','next_safe'):
                seen = []
                cls = gate_class(plan['students']['heads'],arm,frozen['models'][arm],seen)
                result = replay(ep,case,worker,parent,cls,2,on_change=consume)
                expected = events[arm.split('_')[0]]
                if expected is None:
                    if seen:
                        raise ValueError('Unexpected decision')
                elif len(seen)!=1 or seen[0]['choice']!=row['gates'][arm]['choice'] or any(
                        expected[k]!=v for k,v in seen[0]['event'].items()):
                    raise ValueError('Unexpected gate state')
                changes = [{k:c[k] for k in ('frame','head','original','action')} for c in result['changes']]
                if endpoint(result['context'])!=endpoint(row[arm]) or changes!=row[arm]['changes']:
                    raise ValueError('Predicted and executed branches differ')
                row['audit'][arm] = dict(gate=seen,decisions=result['context']['decisions'],changes=changes)
            rows.append(row)
        print(name,ep.number,len(rows),flush=True)
    save(OUT/f'wait-stop-{name}-{part}.json',dict(frozen=digest(MODEL),paths=rows))


def report():
    rows = []
    for name in GROUPS:
        for i in range(PARTS):
            data = read(OUT/f'wait-stop-{name}-{i}.json')
            if data['frozen']!=digest(MODEL):
                raise ValueError('Mixed models')
            rows.extend(data['paths'])
    training = {r['fingerprint'] for r in read(MODEL)['checks']}
    keys = {path_key(r) for r in rows}
    episodes = {r['fingerprint'] for r in rows}
    if (len(episodes)!=15 or training & episodes or len(rows)!=56 or
            keys!={path_key(r) for r in read(SUMMARY)['paths']}):
        raise ValueError('Invalid external comparison')
    summary = metrics(rows)
    print(summary)
    save(OUT/'wait-stop-summary.json',dict(frozen=digest(MODEL),totals=summary,
         by_delay=[metrics([r for r in rows if r['delay']==d]) for d in (0,1)],paths=rows))


def shared_inputs(rows,mode):
    """Calculate retrospective bounds with identical decisions for identical observations."""
    groups = defaultdict(list)
    for row in rows:
        events = row['audit']['next_safe']['gate']
        if not events:
            if endpoint(row['stop'])!=endpoint(row['wait']):
                raise ValueError('No decision but different outcomes')
            groups[None].append(row)
            continue
        event = events[0]['event']
        if mode=='next_six':
            key = tuple(features(event))
        elif mode=='next_context':
            key = (event['action'],*event['inputs'],*event['scores'])
        elif mode=='both_six':
            first = row['audit']['first_safe']['gate'][0]['event']
            key = (*features(first),*features(event))
        else:
            raise ValueError('Invalid input set')
        groups[key].append(row)
    conflicts = []
    total = safe = frames = 0
    for subset in groups.values():
        stop = sum(complete(r['stop']) for r in subset)
        delta = [complete(r['wait'])-complete(r['stop']) for r in subset]
        total += stop+max(0,sum(delta))
        safe += stop+(0 if -1 in delta else sum(delta))
        frames += max(sum(r[a]['end']-r['start'] for r in subset) for a in ('stop','wait'))
        if -1 in delta and 1 in delta:
            conflicts.append([dict(key=path_key(r),source=r['source'],episode=r['episode'],gain=g)
                              for r,g in zip(subset,delta,strict=True)])
    return dict(states=len(groups)-(None in groups),best_complete=total,protected_complete=safe,
                best_frames=frames,conflicts=conflicts)


def diagnose():
    source = OUT/'wait-stop-summary.json'
    data = read(source)
    if data['frozen']!=digest(MODEL):
        raise ValueError('Changed model')
    bounds = {m:shared_inputs(data['paths'],m) for m in ('next_six','next_context','both_six')}
    save(OUT/'wait-stop-diagnosis.json',dict(reference=digest(source),bounds=bounds,
         note='Hindsight maxima under identical-input constraints only. No model fitted.'))
    print({k:(v['states'],v['protected_complete'],v['best_frames']) for k,v in bounds.items()})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze',*GROUPS,'report','diagnose'])
    parser.add_argument('part',type=int,choices=range(PARTS),nargs='?',default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=='freeze':
        freeze()
    elif args.stage=='report':
        report()
    elif args.stage=='diagnose':
        diagnose()
    else:
        evaluate(args.stage,args.part)
