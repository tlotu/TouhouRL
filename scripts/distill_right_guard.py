"""Calibrate the first head on its own out-of-fold rightward overrides."""
import argparse
from collections import Counter

import numpy as np
import torch

from scripts.balance_pair_supervision import GROUPS, SOURCES, TRAIN, replay_episodes
from scripts.check_fixed_pair_labels import fit_fold
from scripts.distill_pair_heads import FROZEN, consume, predict, selector
from scripts.label_fixed_pair_delays import OUT, digest, load_nets, load_worker, read, save
from scripts.validate_pair_context import replay


PLAN = OUT/'right-guard-frozen.json'
REFERENCE = OUT/'heads-summary.json'
ARMS = ('retry', 'handoff', 'reject')


def features(scores, x):
    # Delay scores, ranker margin, clearance difference and time-to-contact difference.
    return np.array([*scores, *x[:3]], dtype=np.float64)


def freeze():
    plan = read(FROZEN)
    if digest(FROZEN) != read(REFERENCE)['frozen'] or plan['limit'] != 2:
        raise ValueError('Unexpected head reference')
    sources, episodes, roots = {}, {}, []
    for name in SOURCES:
        for part in (0,1):
            path = OUT/f'first-right-{name}-{part}.json'
            data = read(path)
            if data['frozen'] != digest(FROZEN) or data['training'] != digest(TRAIN):
                raise ValueError('Changed collection source')
            sources[path.name] = digest(path)
            for key, ep in data['episodes'].items():
                if key in episodes:
                    raise ValueError('Duplicate episode')
                episodes[key] = ep
                actual = [(p['start'],p['delay']) for p in ep['paths']
                          if p['changes'] and p['changes'][0]['action']==3]
                visits = [(v['start'],v['delay']) for r in ep['roots'] for v in r['visits']]
                if sorted(actual) != sorted(visits):
                    raise ValueError('Missing training triggers')
                for r in ep['roots']:
                    roots.append(dict(source=name, episode=ep['episode'], group=key, frame=r['frame'],
                                      gains=r['gains'], label=r['label'], visits=r['visits'],
                                      x=features(r['scores'],r['inputs']).tolist()))
    cases = [(k,p['start'],p['delay']) for k,e in episodes.items() for p in e['paths']]
    expected = [(p['group'],p['start'],p['delay']) for p in read(TRAIN)['paths']]
    if sorted(cases)!=sorted(expected) or sorted(episodes)!=sorted(plan['models']):
        raise ValueError('Missing training cases')
    x = np.array([r['x'] for r in roots])
    y = np.sign([r['gains'] for r in roots])
    groups = np.array([r['group'] for r in roots])
    for group in sorted(set(groups)):
        test = groups==group
        coef, bias = fit_fold(x,y,groups,test)
        for i in np.flatnonzero(test):
            scores = x[i] @ coef + bias
            roots[i].update(prediction=scores.tolist(), allow=bool(min(scores)>0))
    coef, bias = fit_fold(x,y,groups,np.zeros(len(roots),dtype=bool))
    counts = Counter(r['label'] for r in roots)
    allowed = Counter(r['label'] for r in roots if r['allow'])
    print(len(cases),sum(len(r['visits']) for r in roots),len(roots),len(set(groups)),counts,allowed)
    save(PLAN, dict(frozen=digest(FROZEN), reference=digest(REFERENCE), sources=sources, checks=roots,
                    counts=counts, allowed=allowed, coef=coef.tolist(), intercept=bias.tolist(),
                    primary='retry', protocol='Episode-weighted unit ridge on paired signs. Require two positive scores.'))


def guarded(ep, case, worker, parent, model, plan, arm):
    attempts = []
    coef, bias = np.array(plan['coef']), np.array(plan['intercept'])

    class Guard(selector(model)):
        def _select(self, geometry, details):
            action = super()._select(geometry, details)
            if self.stage != 0 or action != 3 or not details.get('changed'):
                return action
            values = features(details['scores'], details['context']) @ coef + bias
            accept = arm not in ('reject','block') and min(values)>0
            attempts.append(dict(frame=self.frame, scores=details['scores'], guard=values.tolist(), allow=bool(accept)))
            if accept:
                return action
            details.update(changed=False, proposed=0)
            if arm in ('handoff','reject'):
                self.stage = 1
                self.coef, self.intercept = self.heads[1]
            return 0

    def record(env, change, number):
        skipped = arm in ('handoff','reject') and attempts and not attempts[0]['allow']
        consume(env, change, number+int(bool(skipped)))
        if env.stage==2:
            env.coef = None
        expected = predict(model, np.array(change['inputs']), change['head'])
        np.testing.assert_allclose(expected, change['scores'], atol=1e-10, rtol=0)

    result = replay(ep, case, worker, parent, Guard, 2, on_change=record)
    return dict(result=result['context'], changes=result['changes'], attempts=attempts)


def evaluate(name):
    guard = read(PLAN)
    if digest(FROZEN)!=guard['frozen'] or digest(REFERENCE)!=guard['reference']:
        raise ValueError('Frozen experiment changed')
    plan = read(FROZEN)
    model = plan['students']['heads']
    prior = {(r['fingerprint'],r['start'],r['delay']):r for r in read(REFERENCE)['paths']}
    worker, parent = load_worker(), load_nets()['parent']
    rows = []
    for ep,key,cases in replay_episodes(name,plan):
        for case in cases:
            ref = prior[key,case['start'],case['delay']]
            if ref['parent'] != case['parent']:
                raise ValueError('Parent differs')
            row = {k:ref[k] for k in ('fingerprint','source','episode','start','delay','parent','labels','heads')}
            row['original'] = ref['changes']['heads']
            old = row['original']
            row['audit'] = {}
            trigger = old and old[0]['action']==3
            for arm in ARMS:
                # No intervention can change before the first rightward proposal.
                if not trigger:
                    result = dict(result=row['heads'], changes=old, attempts=[])
                elif arm=='handoff' and row['audit']['retry']['attempts'][0]['allow']:
                    result = row['audit']['retry']
                elif arm=='reject' and not row['audit']['handoff']['attempts'][0]['allow']:
                    result = row['audit']['handoff']
                else:
                    result = guarded(ep,case,worker,parent,model,guard,arm)
                    first = result['attempts'][0]
                    if first['frame']!=old[0]['frame'] or first['scores']!=old[0]['scores']:
                        raise ValueError('Unmatched first rightward proposal')
                    if first['allow'] and (result['changes']!=old or result['result']!=row['heads']):
                        raise ValueError('Accepted proposal changed the rollout')
                row[arm] = result['result']
                row['audit'][arm] = result
            rows.append(row)
        print(name,ep.number,len(rows),flush=True)
    save(OUT/f'right-guard-{name}.json',dict(frozen=digest(PLAN), paths=rows))

def compare(rows, arm, base):
    delta = [int(r[arm]['outcome']=='trace_end')-int(r[base]['outcome']=='trace_end') for r in rows]
    gain = [r[arm]['frames']-r[base]['frames'] for r in rows]
    return dict(rescued=delta.count(1), lost=delta.count(-1), gain=sum(gain))


def block_control(name):
    """Keep retry semantics but block every first-stage rightward proposal."""
    source = OUT/f'right-guard-{name}.json'
    data = read(source)
    guard, plan = read(PLAN), read(FROZEN)
    if data['frozen']!=digest(PLAN) or guard['frozen']!=digest(FROZEN):
        raise ValueError('Control reference differs')
    lookup = {(r['fingerprint'],r['start'],r['delay']):r for r in data['paths']}
    worker, parent = load_worker(), load_nets()['parent']
    for ep,key,cases in replay_episodes(name,plan):
        for case in cases:
            row = lookup.pop((key,case['start'],case['delay']))
            original = row['audit']['retry']
            accepted = [i for i,t in enumerate(original['attempts']) if t['allow']]
            result = original
            if accepted:
                result = guarded(ep,case,worker,parent,plan['students']['heads'],guard,'block')
                prefix = original['attempts'][:accepted[0]] + [dict(original['attempts'][accepted[0]],allow=False)]
                if result['attempts'][:len(prefix)]!=prefix or any(t['allow'] for t in result['attempts']):
                    raise ValueError('Block control diverged before the first accepted proposal')
            row['block'] = result['result']
            row['audit']['block'] = result
    if lookup:
        raise ValueError('Control coverage differs')
    save(OUT/f'right-block-{name}.json',dict(reference=digest(source),paths=data['paths']))


def totals(rows):
    result = {}
    for arm in ('parent','labels','heads',*ARMS,'block'):
        result[arm] = dict(complete=sum(r[arm]['outcome']=='trace_end' for r in rows),
                           frames=sum(r[arm]['frames'] for r in rows),
                           decisions=sum(r[arm]['decisions'] for r in rows),
                           vs_parent=compare(rows,arm,'parent'),vs_heads=compare(rows,arm,'heads'))
    return result


def report():
    rows = []
    for name in GROUPS:
        source = OUT/f'right-guard-{name}.json'
        data = read(OUT/f'right-block-{name}.json')
        if data['reference']!=digest(source) or read(source)['frozen']!=digest(PLAN):
            raise ValueError('Different model')
        rows.extend(data['paths'])
    def keys(paths):
        return sorted((r['fingerprint'],r['start'],r['delay']) for r in paths)
    if keys(rows)!=keys(read(REFERENCE)['paths']) or len(rows)!=56:
        raise ValueError('Missing paths')
    veto = [r for r in rows if r['audit']['retry']['attempts'] and not r['audit']['retry']['attempts'][0]['allow']]
    attempts = [r['audit']['retry'] for r in veto]
    stats = dict(blocked=len(veto), later_right=sum(bool(a['changes'] and a['changes'][0]['action']==3) for a in attempts),
                 later_idle=sum(bool(a['changes'] and a['changes'][0]['action']==0) for a in attempts),
                 handoff_vs_retry=compare(rows,'handoff','retry'), handoff_vs_reject=compare(rows,'handoff','reject'),
                 retry_vs_block=compare(rows,'retry','block'))
    print(totals(rows), stats)
    save(OUT/'right-guard-summary.json',dict(frozen=digest(PLAN), totals=totals(rows), stats=stats,
         by_delay=[totals([r for r in rows if r['delay']==d]) for d in (0,1)],paths=rows))


def diagnose():
    """Compare the two first actions with identical second-stage rules."""
    source = OUT/'right-guard-summary.json'
    data, plan = read(source), read(PLAN)
    if data['frozen'] != digest(PLAN):
        raise ValueError('Diagnostic reference differs')
    train = np.array([r['x'] for r in plan['checks']])
    records = []
    for row in data['paths']:
        attempts = row['audit']['retry']['attempts']
        if not attempts:
            continue
        first = attempts[0]
        x = features(first['scores'], row['original'][0]['inputs'])
        if row['handoff'] != row['heads' if first['allow'] else 'reject']:
            raise ValueError('Unmatched continuation')
        scores = x @ np.array(plan['coef']) + plan['intercept']
        np.testing.assert_allclose(scores, first['guard'], atol=1e-10, rtol=0)
        neutral = scores - x[3]*np.array(plan['coef'][3])
        records.append(dict(source=row['source'], episode=row['episode'], start=row['start'], delay=row['delay'],
                            frame=first['frame'], x=x.tolist(), scores=scores.tolist(), allow=first['allow'],
                            outside=bool(np.any((x<train.min(0)) | (x>train.max(0)))),
                            zero_gap_scores=neutral.tolist(), **compare([row],'heads','reject')))
    counts = {}
    for key,allow in [('accepted',True),('blocked',False)]:
        subset = [r for r in records if r['allow']==allow]
        counts[key] = dict(n=len(subset),longer=sum(r['gain']>0 for r in subset),
                           shorter=sum(r['gain']<0 for r in subset),
                           **{k:sum(r[k] for r in subset) for k in ('rescued','lost','gain')})
    print(counts)
    save(OUT/'right-guard-diagnosis.json',dict(reference=digest(source), counts=counts, records=records,
         negative_gap_training=Counter(r['label'] for r in plan['checks'] if r['x'][3]<0),
         note='Zero-gap scores change one input only and are not new trajectory outcomes.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze',*GROUPS,'report','diagnose',*['block-'+s for s in GROUPS]])
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    if stage=='freeze':
        freeze()
    elif stage=='report':
        report()
    elif stage=='diagnose':
        diagnose()
    elif stage.startswith('block-'):
        block_control(stage[6:])
    else:
        evaluate(stage)
