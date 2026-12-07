"""Replay every rejected departure and diagnose the timing episode's shorter trajectories."""
import argparse
import json
from pathlib import Path

import torch

from scripts.audit_departure_handoffs import FROZEN, branch_status, start_forced_hold
from scripts.audit_departure_stop_recovery import stop_state
from scripts.audit_sequence_pilot_handoffs import PILOT, decision, finish, match_state, prepare, selected
from scripts.audit_training_escape import fork_env
from scripts.collect_idle_departures import features
from scripts.compare_verified_order import CoverageEnv, MOTION, fingerprint, load_capture, load_models, load_worker, summarize
from scripts.distill_protected_sequence import demonstrations, protection, save, train
from scripts.train_replay_hrl import digest


RUN = Path('runs/hrl-young-sequence-protection-001')


def state_key(env):
    return (env.frame, env.position.tobytes(), env.buffer, env.belief, env.previous_features.tobytes(),
            tuple(env.full_ranking), selected(env))


def endpoint(env, reason):
    return dict(end=env.frame, outcome=reason)


def branch(root, action, delay, cache):
    env = start_forced_hold(root, action, delay)
    _, _, done, _, info = env.step(0)
    if env.history[-1]['frame'] != root.frame or env.history[-1]['request'] != action:
        raise ValueError('Forced hold differed')
    path = []
    while not done:
        d = env.audit[-1]
        if len(d['shortlist']) > 2 or d['checked'] > 20:
            raise ValueError('Continuation search exceeded budget')
        # The cache belongs to one episode and one continuation model.
        key = (delay, state_key(env))
        if key in cache:
            result = cache[key]
            break
        path.append(key)
        _, _, done, _, info = env.step(0)
    else:
        result = endpoint(env, info['outcome'])
    for key in path:
        cache[key] = result
    return result


def is_veto(env):
    d = env.audit[-1]
    return d.get('departure_accepted') is False and d.get('first') == 0 and selected(env) == 0


def scan(anchor, case, model, gate, states, indices, cache, timing):
    delay = case['delay']
    env = prepare(anchor, model, gate, delay)
    visits = []
    while True:
        if is_veto(env):
            d = env.audit[-1]
            idle, move = d['geometry']
            if idle != 0 or list(d['geometry']) != d['shortlist']:
                raise ValueError('Rejected move is not the verified backup')
            key = state_key(env)
            if key not in indices:
                arms = [{name: branch(env, a, lag, cache) for name, a in [('idle', 0), ('move', move)]}
                        for lag in (0, 1)]
                indices[key] = len(states)
                states.append(dict(frame=env.frame, position=env.position.tolist(), **stop_state(env),
                                   move=move, geometry=d['geometry'], features=features(d['geometry'], move, env.belief),
                                   arms=arms))
            idx = indices[key]
            if states[idx]['arms'][delay]['idle'] != {k: case['protected'][k] for k in ('end', 'outcome')}:
                raise ValueError('Idle arm did not reproduce the natural continuation')
            visits.append(idx)
        _, _, done, _, info = env.step(0)
        if done:
            break
    result = summarize(dict(start=env.start, end=env.frame, outcome=info['outcome'], decisions=env.audit))
    if result != case['protected']:
        raise ValueError('Protected rollout differs from archive')
    terminal = None
    if timing:
        terminal = branch_status(env, env.start, info['outcome'])
        terminal['branches'] = {a: branch(env, a, delay, cache) for a in terminal.get('other_verified', [])}
    return dict(start=case['start'], delay=delay, protected=result, pilot=case['student'],
                visits=visits, terminal=terminal)


def divergence(anchor, case, pilot, protected, gate, cache):
    delay = case['delay']
    left, right = [prepare(anchor, m, gate, delay) for m in (pilot, protected)]
    while True:
        match_state(left, right)
        a, b = selected(left), selected(right)
        if a != b:
            break
        left_step, right_step = left.step(0), right.step(0)
        if left_step[2] or right_step[2]:
            if not (left_step[2] and right_step[2] and case['student'] ==
                    summarize(dict(start=left.start, end=left.frame, outcome=left_step[4]['outcome'], decisions=left.audit))
                    and endpoint(left, left_step[4]['outcome']) == endpoint(right, right_step[4]['outcome'])):
                raise ValueError('Matched actions failed to reproduce endpoints')
            return None
    if finish(fork_env(left)) != case['student'] or finish(fork_env(right)) != case['protected']:
        raise ValueError('Diverging trajectory control differs')
    return dict(frame=right.frame, position=right.position.tolist(), pilot=decision(left), protected=decision(right),
                veto=is_veto(right), pilot_once_then_protected=branch(right, a, delay, cache) if a is not None else None,
                protected_once_then_pilot=branch(left, b, delay, {}) if b is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=['planner', 'timing'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    frozen = json.loads((RUN/'frozen.json').read_text())
    pilot = json.loads((PILOT/'frozen.json').read_text())
    report = json.loads((RUN/'report.json').read_text())
    base_models, hashes = load_models()
    old_path, anchors = RUN/'protection.json', MOTION/'labels.json'
    if (frozen['pilot'] != digest(PILOT/'frozen.json') or frozen['protection'] != digest(old_path)
            or pilot['gate'] != digest(FROZEN) or hashes['motion'] != pilot['parent']
            or digest(anchors) != pilot['retention']):
        raise ValueError('Frozen inputs differ')
    old = json.loads(old_path.read_text())
    retention = [dict(r, imitate=False, group='retention') for r in json.loads(anchors.read_text())]
    demos = []
    sources = {}
    for filename, checksum in pilot['teacher_sources'].items():
        path = Path(filename)
        if digest(path) != checksum:
            raise ValueError('Demonstrations changed')
        data = json.loads(path.read_text())
        sources[path.stem.split('-')[-2]] = data['source']
        demos.extend(demonstrations(data))
    source = sources[args.source]
    plan = json.loads((MOTION/'frozen.json').read_text())
    gates = json.loads(FROZEN.read_text())['folds']
    worker = load_worker()
    records = []
    for ep in load_capture(Path(source), plan['worker'], include_legacy_shadows=True):
        cases = [c for c in report['training'] if c['source'] == source and c['episode'] == ep.number]
        if not cases:
            continue
        h = fingerprint(ep)
        rows = retention + [r for r in demos if r['group'] != h]
        constraint, groups = protection([r for r in old if r['group'] != h])
        if groups != report['folds'][h]['protection'] or constraint[-1] != frozen['margin']:
            raise ValueError('Protected fold changed')
        model = train(base_models['motion'], rows, top_two=constraint)[0]
        timing = args.source == 'timing' and ep.number == 2
        prior = train(base_models['motion'], rows)[0] if timing else None
        paths, states, indices, cache = [], [], {}, {}
        for c in cases:
            anchor = CoverageEnv([ep], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=c['start'], delay=c['delay']))
            item = scan(anchor, c, model, gates[h], states, indices, cache, timing)
            if timing:
                item['divergence'] = divergence(anchor, c, prior, model, gates[h], cache)
            paths.append(item)
            print(ep.number, c['start'], c['delay'], len(item['visits']), len(states), flush=True)
        records.append(dict(episode=ep.number, fingerprint=h, end=ep.end, states=states, paths=paths))
    if sum(len(r['paths']) for r in records) != (12 if args.source == 'planner' else 8):
        raise ValueError('Incomplete cohort')
    save(args.output, dict(source=source, frozen=digest(RUN/'frozen.json'),
                           report=digest(RUN/'report.json'), episodes=records))


if __name__ == '__main__':
    main()
