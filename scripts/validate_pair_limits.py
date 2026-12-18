"""Freeze one right/idle probe and compare intervention limits on external episodes."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts.audit_sequence_pilot_handoffs import finish, prepare, selected
from scripts.audit_training_escape import fork_env
from scripts.check_fixed_pair_labels import ProbeOrder, choose, fit_fold, inputs
from scripts.compare_verified_order import PRIOR_SHADOW, load_models, safer_choice, summarize
from scripts.label_fixed_pair_delays import (
    LabelAudit, MOTION, OUT, REFERENCE, anchor_at, digest, fingerprint, load_capture,
    load_nets, load_worker, read, save,
)


EXTERNAL = OUT/'external-support.json'
FROZEN = OUT/'pair-limits-frozen.json'
GROUPS = ('fresh', 'archive', 'development')


def freeze():
    training = read(OUT/'paired-label-check.json')
    rows = []
    for name in ('cache', 'switch-guard'):
        path = OUT/f'paired-labels-{name}.json'
        if digest(path) != training['sources'][name]:
            raise ValueError('Training labels changed')
        for ep in read(path)['episodes']:
            rows.extend((ep['fingerprint'], r) for r in ep['roots'])
    groups = np.array([g for g, _ in rows])
    ids = sorted(set(groups.tolist()))
    if ids != sorted(read(REFERENCE)['episodes']) or len(ids) != 14 or len(rows) != 93:
        raise ValueError('Training cohort changed')
    x = np.array([inputs(r['features'], r['geometry']['0'], r['geometry']['3']) for _, r in rows])
    y = np.sign([r['right_minus_idle'] for _, r in rows])
    coef, intercept = fit_fold(x, y, groups, np.zeros(len(rows), dtype=bool))
    external = read(EXTERNAL)
    held = {r['fingerprint'] for r in external['paths']}
    if held.intersection(ids) or len(held) != 15 or len(external['paths']) != 56:
        raise ValueError('External split differs')
    save(FROZEN, dict(training=training['sources'], episodes=ids, external=digest(EXTERNAL),
                      coef=coef.tolist(), intercept=intercept.tolist(), inputs=training['inputs'],
                      primary='twice', controls=['parent', 'once', 'repeated'],
                      probe=digest(Path('scripts/check_fixed_pair_labels.py'))))


def compare(ep, worker, model, cls, case):
    anchor = anchor_at(ep, worker, case)
    parent = finish(prepare(anchor, model, None, case['delay'], env_class=LabelAudit))
    # Some earlier paired runs archived only the endpoint and termination reason.
    expected = case['parent']
    if not {'end', 'outcome'} <= expected.keys() or any(parent[k] != v for k, v in expected.items()):
        raise ValueError('Archived parent baseline changed')
    env = prepare(anchor, model, None, case['delay'], env_class=cls)
    changes, arms = [], {}
    while True:
        d = env.audit[-1]
        changed = d.get('changed', False)
        if changed:
            original, action = safer_choice(d['geometry']), selected(env)
            if {original, action} != {0, 3}:
                raise ValueError('Intervention outside the verified pair')
            x = inputs(env.student_input, d['geometry'][0], d['geometry'][3])
            changes.append(dict(frame=env.frame, original=original, action=action,
                                inputs=x, scores=(x @ cls.coef + cls.intercept).tolist()))
            if len(changes) <= 2:
                # Execute the pending verified hold, then plan all later holds as the parent.
                limited = fork_env(env)
                limited.__class__ = LabelAudit
                name = 'once' if len(changes) == 1 else 'twice'
                arms[name] = finish(limited)
                if [v['frame'] for v in limited.audit if v.get('changed')] != [v['frame'] for v in changes]:
                    raise ValueError('Intervention limit differs')
                if limited.history[len(env.history)]['request'] != action:
                    raise ValueError('Limited intervention not executed')
        _, _, done, _, info = env.step(0)
        if changed and env.history[-1]['request'] != action:
            raise ValueError('Repeated intervention not executed')
        if done:
            break
    repeated = summarize(dict(start=env.start, end=env.frame, outcome=info['outcome'], decisions=env.audit))
    if not changes and repeated != parent:
        raise ValueError('No-change control differs')
    for count, name in enumerate(('once', 'twice'), 1):
        if len(changes) < count:
            arms[name] = repeated
        elif len(changes) == count and arms[name] != repeated:
            raise ValueError('Equal action prefixes produced different outcomes')
    origin = {k:case[k] for k in ('group','fingerprint','source','episode','start','delay')}
    return dict(**origin, parent=parent, repeated=repeated, changes=changes, **arms)


def evaluate(group):
    plan = read(FROZEN)
    if digest(EXTERNAL) != plan['external'] or digest(Path('scripts/check_fixed_pair_labels.py')) != plan['probe']:
        raise ValueError('Frozen inputs changed')
    external = read(EXTERNAL)
    path = Path(f'runs/hrl-young-verified-order-{group}-001.json')
    if digest(path) != external['references'][group] or digest(OUT/'student.pt') != external['checkpoint']:
        raise ValueError('External reference changed')
    reference = read(path)
    cases = [c for c in external['paths'] if c['group'] == group]
    cls = type('FrozenProbe', (ProbeOrder,), dict(coef=np.array(plan['coef']), intercept=np.array(plan['intercept'])))
    worker, model = load_worker(), load_nets()['parent']
    hashes = load_models()[1]
    rows = []
    for source, checksum in reference['sources'].items():
        capture = Path(source)
        if digest(capture) != checksum:
            raise ValueError('Capture changed')
        options = {}
        if group == 'development':
            options['cached_shadow'] = True
        elif group == 'fresh' or capture == PRIOR_SHADOW:
            options['budget_student'] = hashes['motion' if group == 'fresh' else 'original']
        for ep in load_capture(capture, read(MOTION/'frozen.json')['worker'], **options):
            key = fingerprint(ep)
            if key not in reference['episodes']:
                continue
            for c in cases:
                if (c['source'], c['episode']) == (source, ep.number):
                    if key != c['fingerprint'] or key in plan['episodes']:
                        raise ValueError('Episode split mismatch')
                    rows.append(compare(ep, worker, model, cls, c))
            print(group, capture.stem, ep.number, len(rows), flush=True)
    if len(rows) != len(cases) or len({(r['fingerprint'],r['start'],r['delay']) for r in rows}) != len(reference['cases']):
        raise ValueError('Incomplete group')
    save(OUT/f'pair-limits-{group}.json', dict(frozen=digest(FROZEN), paths=rows))


def totals(rows):
    result = {}
    for arm in ('parent', 'once', 'twice', 'repeated'):
        rescued, lost = [], []
        for row in rows:
            base = row['parent']['outcome'] == 'trace_end'
            completed = row[arm]['outcome'] == 'trace_end'
            if base != completed:
                (rescued if completed else lost).append(row['fingerprint'])
        result[arm] = dict(completed=sum(r[arm]['outcome'] == 'trace_end' for r in rows),
                           frames=sum(r[arm]['frames'] for r in rows),
                           rescued=len(rescued), lost=len(lost),
                           rescued_episodes=len(set(rescued)), lost_episodes=len(set(lost)))
    return result


def training_preferences():
    plan = read(FROZEN)
    counts = {}
    for name, expected in plan['training'].items():
        path = OUT/f'paired-labels-{name}.json'
        if digest(path) != expected:
            raise ValueError('Training diagnostic inputs differ')
        for episode in read(path)['episodes']:
            for root in episode['roots']:
                geometry = root['geometry']
                x = inputs(root['features'], geometry['0'], geometry['3'])
                scores = x @ np.array(plan['coef']) + plan['intercept']
                preference = {None:'keep', 0:'idle', 3:'right'}[choose(scores, None)]
                gains = root['right_minus_idle']
                if not any(gains):
                    label = 'tie'
                elif min(gains) < 0 < max(gains):
                    label = 'opposite'
                else:
                    label = 'right' if max(gains) > 0 else 'idle'
                counts.setdefault(label, Counter())[preference] += 1
    return counts


def report():
    rows, shards = [], {}
    for group in GROUPS:
        path = OUT/f'pair-limits-{group}.json'
        shard = read(path)
        if shard['frozen'] != digest(FROZEN):
            raise ValueError('Mixed probe versions')
        shards[group] = digest(path)
        rows.extend(shard['paths'])
    keys = {(r['fingerprint'],r['start'],r['delay']) for r in rows}
    episodes = sorted({r['fingerprint'] for r in rows})
    if len(keys) != 56 or len(rows) != 56 or len(episodes) != 15:
        raise ValueError('External cases differ')
    summary = dict(training_preferences=training_preferences(), all_paths=totals(rows),
                   by_delay=[totals([r for r in rows if r['delay'] == d]) for d in (0, 1)],
                   by_group={g:totals([r for r in rows if r['group'] == g]) for g in GROUPS},
                   by_episode={k:totals([r for r in rows if r['fingerprint'] == k]) for k in episodes})
    save(OUT/'pair-limits-summary.json', dict(frozen=digest(FROZEN), shards=shards, **summary, paths=rows))
    print(summary['all_paths'])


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
