"""Balance right/idle labels within training folds and evaluate frozen selectors."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts.check_fixed_pair_labels import ProbeOrder, choose, fit_fold, inputs
from scripts.compare_verified_order import PRIOR_SHADOW, load_models
from scripts.label_fixed_pair_delays import (
    MOTION, OUT, REFERENCE, digest, fingerprint, load_capture, load_nets, load_worker, read, save,
)
from scripts.validate_pair_limits import GROUPS, compare, totals


PLAN = OUT/'balanced-frozen.json'
TRAIN = OUT/'second-change-all.json'
EXTERNAL = OUT/'pair-limits-summary.json'
LABELS = OUT/'paired-label-check.json'
SOURCES = ('cache', 'switch-guard')


def balanced_inputs(x, y, groups):
    counts = Counter(groups)
    weights = np.array([1/counts[g] for g in groups])
    weights /= weights.sum()
    # Use the same episode-normalized feature scale as the original probe.
    mean = weights @ x
    scale = np.sqrt(weights @ ((x-mean)**2))
    scale[scale <= 1e-8] = 1.
    columns, masses = [], []
    for target in y.T:
        w = weights.copy()
        directional = w[target != 0].sum()
        for sign in (-1, 1):
            mask = target == sign
            if not mask.any():
                raise ValueError('Missing a supervision direction')
            w[mask] *= directional / (2*w[mask].sum())
        mass = [w[target == sign].sum() for sign in (-1, 0, 1)]
        np.testing.assert_allclose([sum(mass), mass[0]], [1., mass[2]], atol=1e-12, rtol=0)
        masses.append(mass)
        columns.append(w)
    return mean, scale, np.column_stack(columns), masses


def balanced_fit(x, y, groups):
    mean, scale, weights, masses = balanced_inputs(x, y, groups)
    z = (x-mean)/scale
    design = np.column_stack((z, np.ones(len(z))))
    penalty = np.diag([1.] * x.shape[1] + [0.])
    params = []
    for target, w in zip(y.T, weights.T, strict=True):
        a = design.T * w
        params.append(np.linalg.solve(a @ design + penalty, a @ target))
    params = np.array(params).T
    coef = params[:-1] / scale[:, None]
    return dict(coef=coef.tolist(), intercept=(params[-1] - mean @ coef).tolist(), masses=masses)


def freeze():
    report = read(LABELS)
    rows = []
    for name in SOURCES:
        path = OUT/f'paired-labels-{name}.json'
        if digest(path) != report['sources'][name]:
            raise ValueError('Training labels changed')
        for ep in read(path)['episodes']:
            rows.extend((ep['fingerprint'], i, r) for i, r in enumerate(ep['roots']))
    groups = np.array([g for g, _, _ in rows])
    ids = sorted(set(groups.tolist()))
    if ids != sorted(read(REFERENCE)['episodes']) or len(ids) != 14 or len(rows) != 93:
        raise ValueError('Training cohort differs')
    if read(TRAIN)['reference'] != digest(LABELS):
        raise ValueError('Original fold report differs')
    held = {r['fingerprint'] for r in read(EXTERNAL)['paths']}
    if held.intersection(ids) or len(held) != 15:
        raise ValueError('Evaluation split differs')
    x = np.array([inputs(r['features'], r['geometry']['0'], r['geometry']['3']) for _, _, r in rows])
    y = np.sign([r['right_minus_idle'] for _, _, r in rows])
    previous = {(r['group'], r['root']):r for r in report['folds']}
    models, checks = {}, []
    for group in ids:
        test = groups == group
        coef, intercept = fit_fold(x, y, groups, test)
        model = models[group] = balanced_fit(x[~test], y[~test], groups[~test])
        for idx in np.flatnonzero(test):
            _, i, root = rows[idx]
            ref = previous[group, i]
            np.testing.assert_allclose(x[idx] @ coef + intercept, ref['scores'], atol=1e-12, rtol=0)
            scores = x[idx] @ np.array(model['coef']) + model['intercept']
            checks.append(dict(group=group, root=i, label=ref['label'], parent=root['parent'],
                               original=ref['probe'], scores=scores.tolist(), preference=choose(scores, None),
                               balanced=choose(scores, root['parent'])))
    save(PLAN, dict(training=digest(TRAIN), external=digest(EXTERNAL), labels=digest(LABELS),
                    primary='twice', models=models, pooled=balanced_fit(x, y, groups), checks=checks,
                    weighting='per delay, equal total idle/right weight; ties retain episode-normalized weight'))
    for label in ('idle', 'right'):
        subset = [r for r in checks if r['label'] == label]
        print(label, {k:dict(Counter(r[k] for r in subset)) for k in ('parent','original','preference','balanced')})


def replay_episodes(name, plan):
    training = name in SOURCES
    archive = TRAIN if training else EXTERNAL
    if digest(archive) != plan['training' if training else 'external']:
        raise ValueError('Reference results changed')
    cases = read(archive)['paths']
    if training:
        reference = read(REFERENCE)
        cases = [dict(c, fingerprint=c['group']) for c in cases
                 if Path(c['source']).stem == f'laser-planner-{name}-shadow']
    else:
        path = Path(f'runs/hrl-young-verified-order-{name}-001.json')
        if digest(path) != read(OUT/'external-support.json')['references'][name]:
            raise ValueError('External capture reference changed')
        reference = read(path)
        cases = [c for c in cases if c['group'] == name]
    hashes = load_models()[1]
    worker_hash = read(MOTION/'frozen.json')['worker']
    matched = 0
    for source in sorted({c['source'] for c in cases}):
        path = Path(source)
        if digest(path) != reference['sources'][source]:
            raise ValueError('Recording changed')
        options = {}
        if training or name == 'development':
            options['cached_shadow'] = True
        elif name == 'fresh' or path == PRIOR_SHADOW:
            options['budget_student'] = hashes['motion' if name == 'fresh' else 'original']
        for ep in load_capture(path, worker_hash, **options):
            wanted = [c for c in cases if c['source'] == source and c['episode'] == ep.number]
            if not wanted:
                continue
            key = fingerprint(ep)
            if (key in plan['models']) != training or any(c['fingerprint'] != key for c in wanted):
                raise ValueError('Episode split mismatch')
            yield ep, key, wanted
            matched += len(wanted)
    if matched != len(cases) or not matched:
        raise ValueError('Incomplete replay')


def evaluate(name):
    plan = read(PLAN)
    worker, parent = load_worker(), load_nets()['parent']
    rows = []
    for ep, key, wanted in replay_episodes(name, plan):
        model = plan['models'][key] if name in SOURCES else plan['pooled']
        cls = type('BalancedProbe', (ProbeOrder,), dict(coef=np.array(model['coef']),
                                                      intercept=np.array(model['intercept'])))
        for case in wanted:
            row = compare(ep, worker, parent, cls, case)
            row['original'] = {k:case[k] for k in ('once','twice','repeated')}
            rows.append(row)
        print(name, ep.number, len(rows), flush=True)
    save(OUT/f'balanced-{name}.json', dict(frozen=digest(PLAN), paths=rows))


def report():
    checks = read(PLAN)['checks']
    accuracy = {}
    for label, correct in [('idle', 0), ('right', 3)]:
        subset = [r for r in checks if r['label'] == label]
        accuracy[label] = dict(states=len(subset),
                               correct={k:sum(r[k] == correct for r in subset)
                                        for k in ('parent', 'original', 'preference', 'balanced')},
                               abstentions=sum(r['preference'] is None for r in subset))
    results = dict(accuracy=accuracy)
    for cohort, names in [('training', SOURCES), ('external', GROUPS)]:
        rows = []
        for name in names:
            shard = read(OUT/f'balanced-{name}.json')
            if shard['frozen'] != digest(PLAN):
                raise ValueError('Mixed models')
            rows.extend(shard['paths'])
        if len(rows) != 56 or len({(r['fingerprint'],r['start'],r['delay']) for r in rows}) != 56:
            raise ValueError('Incomplete paired results')
        original = []
        for row in rows:
            controls = dict(parent=row['parent'], fingerprint=row['fingerprint'])
            for arm, result in row['original'].items():
                controls[arm] = dict(result, frames=result['end'] - row['start'])
            original.append(controls)
        results[cohort] = dict(all_paths=totals(rows), original=totals(original), paths=rows,
                               by_delay=[totals([r for r in rows if r['delay']==d]) for d in (0,1)])
        print(cohort, results[cohort]['all_paths'])
    save(OUT/'balanced-summary.json', dict(frozen=digest(PLAN), **results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', *SOURCES, *GROUPS, 'report'])
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    if stage == 'freeze':
        freeze()
    elif stage == 'report':
        report()
    else:
        evaluate(stage)
