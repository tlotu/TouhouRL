"""Distill a budget-aware right/idle selector and compare matched external paths."""
import argparse
from collections import Counter

import numpy as np
import torch

from scripts.balance_pair_supervision import GROUPS, balanced_fit, replay_episodes
from scripts.collect_pair_context import ContextOrder
from scripts.label_fixed_pair_delays import OUT, digest, load_nets, load_worker, read, save
from scripts.validate_pair_context import replay


TARGETS = OUT/'correction-targets.json'
PREVIOUS = OUT/'trigger-summary.json'
PLAN = OUT/'stage-frozen.json'
ARMS = ('zero', 'labels', 'staged')


class StagedOrder(ContextOrder):
    # Number of further corrections if this proposal is used.
    remaining_after_hold = 1

    def _probe_inputs(self, geometry, prior_geometry):
        x = super()._probe_inputs(geometry, prior_geometry)
        return [*x, self.remaining_after_hold]


def freeze():
    data = read(TARGETS)
    if data['reference'] != digest(OUT/'correction-summary.json'):
        raise ValueError('Correction report changed')
    previous = read(PREVIOUS)
    prior = read(OUT/'trigger-frozen.json')
    if previous['frozen'] != digest(OUT/'trigger-frozen.json') or prior['shards'] != data['labels']:
        raise ValueError('Previous cohort differs')
    records = {}
    for name, expected in data['labels'].items():
        path = OUT/f'trigger-labels-{name}.json'
        if digest(path) != expected:
            raise ValueError('Original labels changed')
        for group, roots in read(path)['episodes'].items():
            for i, root in enumerate(roots):
                records[group,i] = root
    rows = data['targets']
    keys = {(r['group'],r['index'],r['remaining_after_hold']) for r in rows}
    expected = {(g,i,2-v['number']) for (g,i),root in records.items() for v in root['visits']}
    if keys != expected or len(keys) != len(rows) or len(rows) != 68:
        raise ValueError('Stage target coverage differs')
    original = []
    for r in rows:
        root = records[r['group'],r['index']]
        if r['inputs'] != root['inputs'] or (not r['remaining_after_hold'] and
                                             r['right_minus_idle'] != root['right_minus_idle']):
            raise ValueError('State or last-stage supervision differs')
        original.append(root['right_minus_idle'])
    groups = np.array([r['group'] for r in rows])
    held = {r['fingerprint'] for r in previous['external']['paths']}
    if len(held) != 15 or held.intersection(prior['models']) or not set(groups) <= prior['models'].keys():
        raise ValueError('External split changed')
    x = np.array([r['inputs'] for r in rows])
    remaining = np.array([r['remaining_after_hold'] for r in rows])
    y = np.sign([r['right_minus_idle'] for r in rows])
    np.testing.assert_array_equal(y, [r['signs'] for r in rows])
    students = dict(zero=balanced_fit(x, np.sign(original), groups),
                    labels=balanced_fit(x, y, groups),
                    staged=balanced_fit(np.column_stack((x,remaining)), y, groups))
    save(PLAN, dict(targets=digest(TARGETS), previous=digest(PREVIOUS), external=prior['external'],
                    models=sorted(prior['models']), training_groups=sorted(set(groups.tolist())),
                    students=students, primary='staged', limit=2, remaining_counts=Counter(remaining.tolist()),
                    protocol='Same 68 rows. Zero uses original targets. Labels and staged use correction targets.'))


def consume(env, change, number):
    if env.remaining_after_hold != 2-number or change['inputs'][-1] != 2-number:
        raise ValueError('Incorrect remaining budget at intervention')
    env.remaining_after_hold = max(0, env.remaining_after_hold - 1)


def evaluate(name):
    plan = read(PLAN)
    if digest(PREVIOUS) != plan['previous'] or digest(TARGETS) != plan['targets']:
        raise ValueError('Frozen references changed')
    old = {(r['fingerprint'],r['start'],r['delay']):r for r in read(PREVIOUS)['external']['paths']}
    worker, parent = load_worker(), load_nets()['parent']
    classes = {}
    for arm, student in plan['students'].items():
        base = StagedOrder if arm == 'staged' else ContextOrder
        classes[arm] = type('FrozenSelector', (base,), dict(coef=np.array(student['coef']),
                                                          intercept=np.array(student['intercept'])))
    rows = []
    for ep, key, cases in replay_episodes(name, plan):
        for case in cases:
            ref = old[key,case['start'],case['delay']]
            if ref['parent'] != case['parent']:
                raise ValueError('Original parent baseline differs')
            row = {k:case[k] for k in ('fingerprint','source','episode','start','delay','parent')}
            row.update(previous=ref['after'], changes={})
            for arm, cls in classes.items():
                result = replay(ep, case, worker, parent, cls, plan['limit'],
                                on_change=consume if arm == 'staged' else None)
                row[arm] = result['context']
                row['changes'][arm] = result['changes']
            rows.append(row)
        print(name, ep.number, len(rows), flush=True)
    save(OUT/f'stage-{name}.json', dict(frozen=digest(PLAN), paths=rows))


def totals(rows):
    result = {}
    for arm in ('parent','previous',*ARMS):
        delta = [int(r[arm]['outcome']=='trace_end')-int(r['parent']['outcome']=='trace_end') for r in rows]
        result[arm] = dict(complete=sum(r[arm]['outcome']=='trace_end' for r in rows),
                           frames=sum(r[arm]['frames'] for r in rows),
                           rescued=delta.count(1), lost=delta.count(-1))
    return result


def report():
    rows, groups = [], {}
    for name in GROUPS:
        data = read(OUT/f'stage-{name}.json')
        if data['frozen'] != digest(PLAN):
            raise ValueError('Mixed stage checkpoints')
        groups[name] = totals(data['paths'])
        rows.extend(data['paths'])
    expected = {(r['fingerprint'],r['start'],r['delay']) for r in read(PREVIOUS)['external']['paths']}
    if len(rows) != 56 or {(r['fingerprint'],r['start'],r['delay']) for r in rows} != expected:
        raise ValueError('Missing external paths')
    save(OUT/'stage-summary.json', dict(frozen=digest(PLAN), paths=rows, all_paths=totals(rows),
         by_delay=[totals([r for r in rows if r['delay']==d]) for d in (0,1)], by_group=groups))
    print(totals(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', *GROUPS, 'report'])
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    if stage == 'freeze':
        freeze()
    elif stage == 'report':
        report()
    else:
        evaluate(stage)
