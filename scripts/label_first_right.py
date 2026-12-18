"""Collect out-of-fold first rightward overrides with one later correction per arm."""
import argparse
from collections import Counter

import numpy as np
import torch

from scripts.audit_departure_stop_recovery import stop_state
from scripts.audit_pair_correction import continuation
from scripts.balance_pair_supervision import SOURCES, TRAIN, replay_episodes
from scripts.distill_pair_heads import CONFIG, FROZEN, TARGETS, consume, fit, predict, selector
from scripts.distill_context_changes import preference
from scripts.label_context_changes import BASE, endpoint, identity
from scripts.label_fixed_pair_delays import OUT, digest, load_nets, load_worker, read, save
from scripts.validate_pair_context import replay


def fold(plan, key):
    targets = read(TARGETS)['targets']
    training = [r for r in targets if r['group'] != key]
    model = fit(np.array([r['inputs'] for r in training]), np.array([r['signs'] for r in training]),
                np.array([r['group'] for r in training]), np.array([1-r['remaining_after_hold'] for r in training]), 2)
    expected = {(c['index'],c['stage']):c['scores']['heads'] for c in plan['checks'] if c['group']==key}
    for r in targets:
        if r['group'] == key:
            stage = 1-r['remaining_after_hold']
            np.testing.assert_allclose(predict(model, np.array(r['inputs']), stage),
                                       expected.pop((r['index'],stage+1)), atol=1e-10, rtol=0)
    if expected or (len(training)==len(targets) and model != plan['students']['heads']):
        raise ValueError('Held-out selector mismatch')
    return model


def collect(ep, cases, model, worker, parent):
    cls = selector(model)
    roots, paths, cache = {}, [], {}
    for case in cases:
        visited = []

        def inspect(env, change, number):
            consume(env, change, number)
            if number != 1 or change['action'] != 3:
                return
            state = dict(frame=env.frame, position=env.position.tolist(), **stop_state(env))
            key = identity(state, change['inputs'])
            if key not in roots:
                # Both branches now use the same frozen second head, at most once.
                trials = [{name:continuation(env, action, lag, cache) for name,action in [('idle',0),('right',3)]}
                          for lag in (0,1)]
                gains = [t['right']['one']['end']-t['idle']['one']['end'] for t in trials]
                roots[key] = dict(**state, inputs=change['inputs'], scores=change['scores'], trials=trials,
                                  gains=gains, label=preference(gains), visits=[])
            root = roots[key]
            if root['scores'] != change['scores']:
                raise ValueError('Duplicate has different scores')
            root['visits'].append(dict(start=case['start'], delay=case['delay']))
            visited.append(root['trials'][case['delay']])

        result = replay(ep, case, worker, parent, cls, 2, on_change=inspect)
        if visited:
            trial, = visited
            if trial['idle']['zero'] != endpoint(case['parent']) or trial['right']['one'] != endpoint(result['context']):
                raise ValueError('Natural continuation differs')
            actual = [{k:c[k] for k in ('frame','original','action','scores')} for c in result['changes'][1:]]
            correction = trial['right']['correction']
            if actual != ([correction] if correction else []):
                raise ValueError('Later correction differs')
        paths.append(dict(start=case['start'], delay=case['delay'], parent=case['parent'], **result))
    return dict(episode=ep.number, roots=list(roots.values()), paths=paths)


def main(name, part):
    plan = read(FROZEN)
    plan['training'] = read(BASE)['training']
    if plan['targets'] != digest(TARGETS) or plan['training'] != digest(TRAIN) or CONFIG != plan['config']:
        raise ValueError('Frozen sources differ')
    worker, parent = load_worker(), load_nets()['parent']
    episodes = {}
    for i,(ep,key,cases) in enumerate(replay_episodes(name,plan)):
        if i % 2 != part:
            continue
        episodes[key] = collect(ep, cases, fold(plan,key), worker, parent)
        print(name, ep.number, Counter(r['label'] for r in episodes[key]['roots']), flush=True)
    save(OUT/f'first-right-{name}-{part}.json',dict(frozen=digest(FROZEN), training=digest(TRAIN), episodes=episodes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=SOURCES)
    parser.add_argument('part', type=int, choices=[0,1])
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args.name, args.part)
