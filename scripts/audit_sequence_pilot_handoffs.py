"""Replay first action disagreements and hand successful prefixes back to the other ranker."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_departure_handoffs import FROZEN, start_forced_hold
from scripts.audit_departure_stop_recovery import RankedDeparture, stop_state
from scripts.audit_training_escape import fork_env
from scripts.compare_verified_order import (CoverageEnv, MOTION, fingerprint, load_capture, load_models,
                                           load_worker, restore, summarize)
from scripts.distill_cross_episode_teacher import demonstrations
from scripts.train_budget_first_miss import train
from scripts.train_replay_hrl import digest


PILOT = Path('runs/hrl-young-sequence-pilot-001')


def prepare(anchor, model, gate, delay, *, env_class=RankedDeparture):
    env, _ = restore(anchor, duration=None)
    env.__class__ = env_class
    env.model, env.gate, env.fixed_delay, env.audit = model, gate, delay, []
    env._prepare()
    return env


def selected(env):
    return env.choices[0].route.actions[0] if env.choices else None


def match_state(left, right):
    if (left.frame != right.frame or not np.array_equal(left.position, right.position)
            or left.buffer != right.buffer or left.belief != right.belief
            or not np.array_equal(left.previous_features, right.previous_features)):
        raise ValueError('Common input history produced different states')


def advance(env, action):
    if action is None or action != selected(env):
        raise ValueError('Expected a verified first action')
    frame = env.frame
    _, _, done, _, info = env.step(0)
    if (env.history[-1]['request'], env.history[-1]['frame']) != (action, frame):
        raise ValueError('First hold did not execute')
    return info['outcome'] if done else None


def finish(env):
    while True:
        _, _, done, _, info = env.step(0)
        if done:
            result = summarize(dict(start=env.start, end=env.frame, decisions=env.audit, outcome=info['outcome']))
            return result


def decision(env):
    return dict(action=selected(env), **stop_state(env), audit=env.audit[-1])


def prefix_trials(donor, receiver):
    origin = donor.frame
    trials = []
    while True:
        action, other = selected(donor), selected(receiver)
        frame = donor.frame
        mismatch = action != other
        if mismatch:
            receiver = start_forced_hold(receiver, action, receiver.fixed_delay)
        outcome = advance(donor, action)
        if advance(receiver, action) != outcome:
            raise ValueError('Matched hold produced different outcomes')
        match_state(donor, receiver)
        # A matching next action leaves the immediately preceding handoff result unchanged.
        if mismatch:
            result = dict(end=receiver.frame, outcome=outcome) if outcome else finish(fork_env(receiver))
            trials.append(dict(frame=frame, prefix_frames=receiver.frame-origin, donor=action, receiver=other,
                               handed_back=outcome is None, end=result['end'], outcome=result['outcome']))
            if result['outcome'] == 'trace_end':
                return trials
        if outcome:
            raise ValueError('Successful donor ended before a successful prefix was found')


def inspect(ep, worker, case, gate, models, *, env_class=RankedDeparture):
    anchor = CoverageEnv([ep], worker, verify=True)
    anchor.reset(seed=0, options=dict(episode=0, frame=case['start'], delay=case['delay']))
    envs = {name: prepare(anchor, model, gate, case['delay'], env_class=env_class) for name, model in models.items()}
    old, new = envs.values()
    match_state(old, new)
    while selected(old) == selected(new):
        action = selected(old)
        if advance(old, action) or advance(new, action):
            raise ValueError('No executed divergence before endpoint')
        match_state(old, new)
    endpoints = {name: finish(fork_env(env)) for name, env in envs.items()}
    if any(result != case[name] for name, result in endpoints.items()):
        raise ValueError('Full control replay differs from archived pilot')
    winner, loser = ('baseline', 'student') if case['baseline']['outcome'] == 'trace_end' else ('student', 'baseline')
    donor, receiver = envs[winner], envs[loser]
    root = dict(frame=donor.frame, position=donor.position.tolist(), **{n: decision(e) for n, e in envs.items()})
    reverse = None
    if selected(receiver) is not None:
        other = start_forced_hold(donor, selected(receiver), donor.fixed_delay)
        check = fork_env(receiver)
        action = selected(receiver)
        outcome = advance(other, action)
        if advance(check, action) != outcome:
            raise ValueError('Reverse hold differed')
        match_state(other, check)
        reverse = dict(end=other.frame, outcome=outcome) if outcome else finish(other)
        reverse = {k: reverse[k] for k in ('end', 'outcome')}
    return dict(**case, fingerprint=fingerprint(ep), winner=winner, root=root, reverse_once=reverse,
                prefixes=prefix_trials(donor, receiver))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    torch.set_num_threads(1)
    frozen = json.loads((PILOT/'frozen.json').read_text())
    report = json.loads((PILOT/'report.json').read_text())
    base_models, hashes = load_models()
    retention_path = MOTION/'labels.json'
    if (hashes['motion'] != frozen['parent'] or digest(FROZEN) != frozen['gate']
            or digest(retention_path) != frozen['retention']):
        raise ValueError('Frozen pilot inputs changed')
    rows = []
    for filename, checksum in frozen['teacher_sources'].items():
        path = Path(filename)
        if digest(path) != checksum:
            raise ValueError('Teacher source changed')
        rows.extend(demonstrations(json.loads(path.read_text())))
    retention = [dict(r, imitate=False, group='retention') for r in json.loads(retention_path.read_text())]
    if Counter(r['group'] for r in rows) != frozen['training_rows'] or len(retention) != frozen['retention_rows']:
        raise ValueError('Pilot training inputs differ')
    cases = [c for c in report['training'] if (c['baseline']['outcome'] == 'trace_end')
             != (c['student']['outcome'] == 'trace_end')]
    gates = json.loads(FROZEN.read_text())['folds']
    plan = json.loads((MOTION/'frozen.json').read_text())
    worker = load_worker()
    results = []
    for source in sorted({c['source'] for c in cases}):
        for ep in load_capture(Path(source), plan['worker'], include_legacy_shadows=True):
            chosen = [c for c in cases if c['source'] == source and c['episode'] == ep.number]
            if not chosen:
                continue
            key = fingerprint(ep)
            base = base_models['motion']
            model, _ = train(base, retention + [r for r in rows if r['group'] != key])
            for case in chosen:
                result = inspect(ep, worker, case, gates[key], dict(baseline=base, student=model))
                results.append(result)
                print(source, ep.number, case['start'], case['delay'], result['root']['frame'],
                      result['prefixes'][-1], flush=True)
    if len(results) != len(cases) or Counter(r['winner'] for r in results) != {'baseline': 3, 'student': 4}:
        raise ValueError('Changed training cohort differs')
    with args.output.open('x') as stream:
        json.dump(dict(frozen=digest(PILOT/'frozen.json'), report=digest(PILOT/'report.json'), cases=results),
                  stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
