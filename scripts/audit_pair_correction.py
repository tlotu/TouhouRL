"""Compare both verified root actions with zero or one later policy correction."""
import argparse
from collections import Counter

import numpy as np
import torch

from scripts.audit_departure_handoffs import start_forced_hold
from scripts.audit_departure_stop_recovery import stop_state
from scripts.audit_protected_departures import branch
from scripts.audit_sequence_pilot_handoffs import advance, prepare, selected
from scripts.balance_pair_supervision import SOURCES, replay_episodes
from scripts.collect_pair_context import ContextOrder
from scripts.compare_verified_order import safer_choice
from scripts.distill_context_changes import FROZEN, preference
from scripts.label_context_changes import ARCHIVE, BASE, endpoint, identity
from scripts.label_fixed_pair_delays import LabelAudit, OUT, anchor_at, digest, load_nets, load_worker, read, save


def continuation(root, action, delay, cache):
    env = start_forced_hold(root, action, delay)
    reason = advance(env, action)
    while not reason:
        decision = env.audit[-1]
        if decision['checked'] > 20 or len(decision['shortlist']) > 2:
            raise ValueError('Search budget exceeded')
        if decision.get('changed'):
            original = safer_choice(decision['geometry'])
            changed = selected(env)
            if {original, changed} != {0, 3}:
                raise ValueError('Unexpected correction outside the verified pair')
            # The two continuations share their entire prefix up to this decision.
            env.__class__ = LabelAudit
            return dict(zero=branch(env, original, delay, cache), one=branch(env, changed, delay, cache),
                        correction=dict(frame=env.frame, original=original, action=changed,
                                        scores=decision['scores']))
        _, _, done, _, info = env.step(0)
        if done:
            reason = info['outcome']
    end = dict(end=env.frame, outcome=reason)
    return dict(zero=end, one=end, correction=None)


def inspect(ep, cls, parent, worker, record, controls, cache):
    visits = [v for v in record['visits'] if v['number'] == 1]
    first = visits[0]
    anchor = anchor_at(ep, worker, first)
    env = prepare(anchor, parent, None, first['delay'], env_class=cls)
    while not env.audit[-1].get('changed'):
        if env.step(0)[2]:
            raise ValueError('Archived first change missing')
    decision = env.audit[-1]
    state = dict(frame=env.frame, position=env.position.tolist(), **stop_state(env))
    if (identity(state, decision['context']) != identity(record, record['inputs'])
            or selected(env) != record['proposed'] or safer_choice(decision['geometry']) != record['parent']):
        raise ValueError('First disagreement state differs')
    trials = []
    for delay in (0, 1):
        arms = {name:continuation(env, action, delay, cache) for name, action in [('idle',0), ('right',3)]}
        if {k:v['zero'] for k,v in arms.items()} != record['trials'][delay]:
            raise ValueError('Uncorrected labels differ')
        gains = {k:arms['right'][k]['end'] - arms['idle'][k]['end'] for k in ('zero','one')}
        trials.append(dict(delay=delay, **arms, gains=gains))
    for visit in visits:
        ref = controls[visit['start'],visit['delay']]
        actual = trials[visit['delay']]['right' if record['proposed'] == 3 else 'idle']
        expected = [{k:c[k] for k in ('frame','original','action','scores')} for c in ref['changes'][1:]]
        if actual['one'] != endpoint(ref['context']) or expected != ([actual['correction']] if actual['correction'] else []):
            raise ValueError('Corrected policy trajectory differs')
    labels = {k:preference([t['gains'][k] for t in trials]) for k in ('zero','one')}
    return dict(episode=ep.number, frame=env.frame, visits=visits, parent=record['parent'],
                proposed=record['proposed'], labels=labels, trials=trials)


def collect(name, part):
    plan = read(BASE)
    path = OUT/f'trigger-labels-{name}.json'
    data = read(path)
    archive = read(ARCHIVE)
    if (digest(path) != read(FROZEN)['shards'][name] or data['archive'] != digest(ARCHIVE)
            or archive['frozen'] != digest(BASE)):
        raise ValueError('Archived labels or policy changed')
    worker, parent = load_worker(), load_nets()['parent']
    rows = []
    for index, (ep, key, _) in enumerate(replay_episodes(name, plan)):
        if index % 2 != part:
            continue
        controls = {(r['start'],r['delay']):r for r in archive['training']['paths'] if r['fingerprint']==key}
        model = plan['models'][key]
        cls = type('FrozenContext', (ContextOrder,), dict(coef=np.array(model['coef']),
                                                       intercept=np.array(model['intercept'])))
        cache = {}
        for i, root in enumerate(data['episodes'][key]):
            if any(v['number'] == 1 for v in root['visits']):
                result = inspect(ep, cls, parent, worker, root, controls, cache)
                rows.append(dict(source=name, group=key, index=i, **result))
        print(name, ep.number, len(rows), flush=True)
    save(OUT/f'correction-{name}-{part}.json', dict(labels=digest(path), model=digest(BASE), rows=rows))


def report():
    rows = []
    for name in SOURCES:
        path = OUT/f'trigger-labels-{name}.json'
        for part in (0,1):
            data = read(OUT/f'correction-{name}-{part}.json')
            if data['labels'] != digest(path) or data['model'] != digest(BASE):
                raise ValueError('Mixed correction experiments')
            rows.extend(data['rows'])
    visits = [(r['group'],v['start'],v['delay']) for r in rows for v in r['visits']]
    expected = [(r['fingerprint'],r['start'],r['delay']) for r in read(ARCHIVE)['training']['paths'] if r['changes']]
    if sorted(visits) != sorted(expected) or len({(r['group'],r['index']) for r in rows}) != len(rows):
        raise ValueError('First-change cohort differs')
    stats = []
    for delay in (0,1):
        counts = Counter()
        for r in rows:
            t = r['trials'][delay]
            a,b = t['gains']['zero'],t['gains']['one']
            if a*b < 0:
                counts['reversed'] += 1
            elif a == 0 and b != 0:
                counts['new_preference'] += 1
            elif a != 0 and b == 0:
                counts['became_tie'] += 1
            else:
                counts['same'] += 1
        stats.append(counts)
    transitions = Counter(r['labels']['zero']+'->'+r['labels']['one'] for r in rows)
    print(len(rows), len(visits), stats, transitions)
    save(OUT/'correction-summary.json', dict(model=digest(BASE), by_delay=stats, transitions=transitions, rows=rows))


def export_targets():
    """Retain both targets if a state occurred with two different budgets."""
    path = OUT/'correction-summary.json'
    data = read(path)
    if data['model'] != digest(BASE):
        raise ValueError('Correction policy differs')
    first = {(r['group'], r['index']):r for r in data['rows']}
    targets = []
    plan = read(FROZEN)
    for source in SOURCES:
        labels = OUT/f'trigger-labels-{source}.json'
        if digest(labels) != plan['shards'][source]:
            raise ValueError('Trigger identities changed')
        for key, records in read(labels)['episodes'].items():
            for index, record in enumerate(records):
                for number in sorted({v['number'] for v in record['visits']}):
                    gains = record['right_minus_idle']
                    if number == 1:
                        trials = first.pop((key,index))['trials']
                        if gains != [t['gains']['zero'] for t in trials]:
                            raise ValueError('Original root label mismatch')
                        gains = [t['gains']['one'] for t in trials]
                    targets.append(dict(source=source, group=key, index=index, frame=record['frame'],
                                        remaining_after_hold=2-number, inputs=record['inputs'],
                                        right_minus_idle=gains, signs=np.sign(gains).tolist()))
    if first or len(targets) != len({(r['group'],r['index'],r['remaining_after_hold']) for r in targets}):
        raise ValueError('Incomplete or duplicated target')
    save(OUT/'correction-targets.json', dict(reference=digest(path), labels=plan['shards'], targets=targets))
    print(Counter(r['remaining_after_hold'] for r in targets))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=[*SOURCES,'report','targets'])
    parser.add_argument('--part', type=int, choices=[0,1], default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == 'report':
        report()
    elif args.stage == 'targets':
        export_targets()
    else:
        collect(args.stage, args.part)
