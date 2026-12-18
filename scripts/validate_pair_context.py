"""Check causal pair context with the established balanced fit and two-change limit."""
import argparse
from collections import Counter

import numpy as np
import torch

from scripts.balance_pair_supervision import GROUPS, PLAN, SOURCES, balanced_fit, replay_episodes
from scripts.check_fixed_pair_labels import choose
from scripts.collect_pair_context import ContextOrder
from scripts.compare_verified_order import safer_choice, summarize
from scripts.label_fixed_pair_delays import OUT, anchor_at, digest, load_nets, load_worker, prepare, read, save


BASELINE = OUT/'balanced-summary.json'


def training_arrays():
    old = read(PLAN)
    if read(BASELINE)['frozen'] != digest(PLAN):
        raise ValueError('Balanced comparison changed')
    previous = {(r['group'],r['root']):r for r in old['checks']}
    rows, sources = [], {}
    for name in SOURCES:
        path = OUT/f'context-inputs-{name}.json'
        sources[name] = digest(path)
        data = read(path)
        labels = OUT/f'paired-labels-{name}.json'
        if data['labels'] != digest(labels):
            raise ValueError('Context labels differ')
        for ep in read(labels)['episodes']:
            key = ep['fingerprint']
            for i, root in enumerate(ep['roots']):
                rows.append((previous[key,i], data['features'][key][i], root['right_minus_idle']))
    groups = np.array([r['group'] for r, _, _ in rows])
    x = np.array([v for _, v, _ in rows])
    y = np.sign([gain for _, _, gain in rows])
    if set(groups) != old['models'].keys() or len(rows) != len(previous):
        raise ValueError('Label cohort differs')
    return old, rows, groups, x, y, sources


def freeze(version):
    old, rows, groups, x, y, sources = training_arrays()
    if version == 'movement':
        x = x[:,:21]
    models, checks = {}, []
    for key, ref in old['models'].items():
        test = groups == key
        base = balanced_fit(x[~test,:3], y[~test], groups[~test])
        for field in ('coef', 'intercept'):
            np.testing.assert_allclose(base[field], ref[field], rtol=0, atol=1e-12)
        model = models[key] = balanced_fit(x[~test], y[~test], groups[~test])
        scores = x[test] @ np.array(model['coef']) + model['intercept']
        for i, prediction in zip(np.flatnonzero(test), scores, strict=True):
            record = rows[i][0]
            checks.append(dict(group=key, root=record['root'], label=record['label'], parent=record['parent'],
                               balanced=record['balanced'], scores=prediction.tolist(),
                               preference=choose(prediction, None), context=choose(prediction, record['parent'])))
    save(OUT/f'{version}-frozen.json', dict(training=old['training'], external=old['external'], baseline=digest(BASELINE),
                      sources=sources, models=models, pooled=balanced_fit(x,y,groups), checks=checks,
                      limit=2, features=x.shape[1], pending_states=int(np.count_nonzero(x[:,12:21].sum(axis=1)))))
    for label in ('idle','right'):
        subset = [r for r in checks if r['label'] == label]
        print(label, {k:dict(Counter(r[k] for r in subset)) for k in ('parent','balanced','preference','context')})


def replay(ep, case, worker, parent, cls, limit, *, on_change=None):
    env = prepare(anchor_at(ep,worker,case), parent, None, case['delay'], env_class=cls)
    changes = []
    eligible = pending = 0
    while True:
        d = env.audit[-1]
        if 'context' in d:
            eligible += 1
            pending += int(any(env.student_input[:,7]))
        if d.get('changed'):
            action = d['proposed']
            original = safer_choice(d['geometry'])
            if {action,original} != {0,3}:
                raise ValueError('Changed action outside verified pair')
            changes.append(dict(frame=env.frame, original=original, action=action,
                                inputs=d['context'], scores=d['scores']))
            if on_change is not None:
                on_change(env, changes[-1], len(changes))
            if len(changes) == limit:
                env.coef = None
        _, _, done, _, info = env.step(0)
        if d.get('changed') and env.history[-1]['request'] != d['proposed']:
            raise ValueError('Intervention did not execute')
        if done:
            break
    result = summarize(dict(start=env.start, end=env.frame, outcome=info['outcome'], decisions=env.audit))
    if len(changes) > limit or (not changes and any(result[k] != case['parent'][k] for k in ('end','outcome'))):
        raise ValueError('Limit or no-change control differs')
    return dict(context=result, changes=changes, eligible=eligible, pending=pending)


def evaluate(name, version):
    frozen = OUT/f'{version}-frozen.json'
    plan = read(frozen)
    if digest(BASELINE) != plan['baseline']:
        raise ValueError('Baseline results changed')
    cohort = 'training' if name in SOURCES else 'external'
    controls = {(r['fingerprint'],r['start'],r['delay']):r for r in read(BASELINE)[cohort]['paths']}
    worker, parent = load_worker(), load_nets()['parent']
    rows = []
    for ep, key, cases in replay_episodes(name, plan):
        model = plan['models'][key] if name in SOURCES else plan['pooled']
        cls = type('FrozenContext', (ContextOrder,), dict(coef=np.array(model['coef']),
                                                       intercept=np.array(model['intercept'])))
        for c in cases:
            old = controls[key,c['start'],c['delay']]
            if any(c['parent'][k] != old['parent'][k] for k in ('end','outcome')):
                raise ValueError('Parent archive changed')
            result = replay(ep, c, worker, parent, cls, plan['limit'])
            rows.append(dict(source=c['source'], episode=ep.number, fingerprint=key, start=c['start'],
                             delay=c['delay'], parent=old['parent'], balanced=old['twice'], **result))
        print(name, ep.number, len(rows), flush=True)
    save(OUT/f'{version}-eval-{name}.json', dict(frozen=digest(frozen), paths=rows))


def totals(rows):
    result = {}
    for arm in ('parent', 'balanced', 'context'):
        done = [r[arm]['outcome'] == 'trace_end' for r in rows]
        original = [r['parent']['outcome'] == 'trace_end' for r in rows]
        result[arm] = dict(completed=sum(done), frames=sum(r[arm]['frames'] for r in rows),
                           rescued=sum(a and not b for a,b in zip(done, original)),
                           lost=sum(b and not a for a,b in zip(done, original)))
    return result


def ablations():
    """Measure feature groups on training folds only, without changing the replay model."""
    plan = read(OUT/'context-frozen.json')
    checks = {(r['group'],r['root']):r for r in plan['checks']}
    _, rows, groups, x, y, sources = training_arrays()
    if plan['sources'] != sources:
        raise ValueError('Feature diagnostic inputs changed')
    blocks = dict(balanced=x[:,:3], movement=x[:,:21], temporal=np.column_stack((x[:,:3], x[:,21:])), context=x)
    accuracy = {}
    for name, block in blocks.items():
        correct = Counter()
        for key in plan['models']:
            test = groups == key
            model = balanced_fit(block[~test], y[~test], groups[~test])
            scores = block[test] @ np.array(model['coef']) + model['intercept']
            for idx, prediction in zip(np.flatnonzero(test), scores, strict=True):
                ref = rows[idx][0]
                check = checks[ref['group'],ref['root']]
                action = choose(prediction, check['parent'])
                if name in ('balanced', 'context') and action != check[name]:
                    raise ValueError('Archived fold action differs')
                label = check['label']
                if label in ('right', 'idle'):
                    correct[label] += int(action == (3 if label == 'right' else 0))
        accuracy[name] = correct
    return accuracy


def report(version):
    frozen = OUT/f'{version}-frozen.json'
    results = dict(held_out_correct=ablations())
    for cohort, names in [('training', SOURCES), ('external', GROUPS)]:
        rows = []
        for name in names:
            data = read(OUT/f'{version}-eval-{name}.json')
            if data['frozen'] != digest(frozen):
                raise ValueError('Mixed context versions')
            rows.extend(data['paths'])
        if len(rows) != 56 or len({(r['fingerprint'],r['start'],r['delay']) for r in rows}) != 56:
            raise ValueError('Incomplete evaluation')
        results[cohort] = dict(paths=rows, all_paths=totals(rows),
                               by_delay=[totals([r for r in rows if r['delay']==d]) for d in (0,1)])
        print(cohort, results[cohort]['all_paths'])
    save(OUT/f'{version}-summary.json', dict(frozen=digest(frozen), **results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', *SOURCES, *GROUPS, 'report'])
    parser.add_argument('--version', choices=['context', 'movement'], default='context')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == 'freeze':
        freeze(args.version)
    elif args.stage == 'report':
        report(args.version)
    else:
        evaluate(args.stage, args.version)
