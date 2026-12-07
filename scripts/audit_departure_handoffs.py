"""Replay missed strong departures with matched first holds and two continuation policies."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from agent.boundary_control import feasible_actions
from agent.replay_hrl import HOLD, rebase
from scripts.audit_training_escape import fork_env
from scripts.collect_idle_departures import features
from scripts.compare_verified_order import (CoverageEnv, GeometryAudit, MOTION, fingerprint, load_capture,
                                           load_models, load_worker, restore)
from scripts.evaluate_idle_departure_gate import DepartureOrder
from scripts.evaluate_replay_budget import small_search
from scripts.expand_idle_departure_gate import unique_rows, validate
from scripts.train_grouped_departures import endpoint_groups
from scripts.train_idle_departure_gate import predict
from scripts.train_replay_hrl import digest


FROZEN = Path('runs/hrl-young-idle-legacy-gate-001.json')


def restore_root(ep, row, worker, model):
    start, delay = min(row['origins'])
    anchor = CoverageEnv([ep], worker, verify=True)
    anchor.reset(seed=0, options=dict(episode=0, frame=start, delay=delay))
    env, _ = restore(anchor, duration=None)
    env.__class__ = GeometryAudit
    env.fixed_delay, env.model, env.audit = delay, model, []
    env._prepare()
    while env.frame < row['frame']:
        if env.step(0)[2]:
            raise ValueError('Prefix ended before the archived decision')
    d = env.audit[-1]
    if (env.frame != row['frame'] or d['first'] != 0 or d['proposed'] != row['move']
            or features(d['geometry'], row['move'], env.belief) != row['features']):
        raise ValueError('Archived decision differs')
    return env


def start_forced_hold(root, action, delay, gate=None, *, conditional_class=DepartureOrder, replace_backup=False):
    env = fork_env(root)
    if gate is not None:
        env.__class__ = conditional_class
        env.gate = gate
    env.fixed_delay = delay
    if replace_backup:
        first, _ = env.audit[-1]['shortlist']
        if env.choices or action in env.audit[-1]['shortlist']:
            raise ValueError('Backup intervention requires a missed direction at a failed pair')
        env.choices, checked = env._search_pair([first, action], {})
        if checked > 20:
            raise ValueError('Backup substitution exceeded the search budget')
    else:
        env.choices, _ = small_search(env.scene, env.belief, [action], 2)
    if not env.choices or env.choices[0].route.actions[0] != action:
        raise ValueError('Forced action did not pass verification')
    return env


def forced_continuation(root, action, delay, gate=None, *, conditional_class=DepartureOrder, replace_backup=False):
    env = start_forced_hold(root, action, delay, gate, conditional_class=conditional_class,
                            replace_backup=replace_backup)
    while True:
        _, _, done, _, info = env.step(0)
        if done:
            break
    return env, info['outcome']


def branch_status(env, start, outcome):
    status = dict(end=env.frame, frames=env.frame-start, outcome=outcome,
                  position=env.position.tolist())
    if outcome == 'no_verified_route':
        obs = rebase(env.episode.samples[env.frame].observation, env.position)
        verified = set()
        small_search(env.scene, env.belief, feasible_actions(obs, HOLD), 2, verified=verified)
        last = env.audit[-1]
        if last['frame'] != env.frame or verified.intersection(last['shortlist']):
            raise ValueError('Terminal shortlist differs from independent check')
        status.update(shortlist=last['shortlist'], other_verified=sorted(verified))
    return status


def branch(root, action, delay, gate=None):
    env, outcome = forced_continuation(root, action, delay, gate)
    return branch_status(env, root.frame, outcome), env.history[len(root.history):]


def first_difference(a, b):
    if not a or not b or a[0] != b[0]:
        raise ValueError('Forced first hold differed')
    for x, y in zip(a, b):
        if (x['frame'], x['start']) != (y['frame'], y['start']):
            raise ValueError('Initial state differs before action divergence')
        if x['request'] != y['request']:
            return dict(frame=x['frame'], position=x['start'], student=x['request'], conditional=y['request'])
        if x['end'] != y['end']:
            raise ValueError('Matched actions led to different positions')
    if len(a) != len(b):
        raise ValueError('A policy stopped before any action diverged')
    return None


def inspect(ep, row, worker, model, gate):
    root = restore_root(ep, row, worker, model)
    record = dict(source=ep.source, episode=ep.number, fingerprint=row['fingerprint'], frame=root.frame,
                  position=root.position.tolist(), buffer=asdict(root.buffer), origin=min(row['origins']),
                  move=row['move'], branches=[])
    for index, action in enumerate((0, row['move'])):
        for delay in (0, 1):
            old, a = branch(root, action, delay)
            expected = row['trials'][index][delay]
            if any(old[k] != expected[k] for k in ('outcome', 'frames')):
                raise ValueError('Archived continuation did not reproduce')
            current, b = branch(root, action, delay, gate)
            difference = first_difference(a, b)
            if difference is None and current != old:
                raise ValueError('Identical action history had different outcomes')
            record['branches'].append(dict(action=action, delay=delay, student=old, conditional=current,
                                           first_difference=difference))
    for policy in ('student', 'conditional'):
        record[policy+'_delta'] = [m[policy]['end'] - s[policy]['end']
                                   for s, m in zip(record['branches'][:2], record['branches'][2:])]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    frozen = json.loads(FROZEN.read_text())
    models, hashes = load_models()
    worker = load_worker()
    plan = json.loads((MOTION / 'frozen.json').read_text())
    if hashes['motion'] != frozen['model']:
        raise ValueError('Frozen student changed')
    cases = []
    for filename, checksum in frozen['sources'].items():
        path = Path(filename)
        if digest(path) != checksum:
            raise ValueError('Training labels changed')
        data = json.loads(path.read_text())
        validate(data, hashes['motion'])
        episodes = {fingerprint(ep): ep for ep in load_capture(Path(data['source']), plan['worker'],
                                                              include_legacy_shadows=True)}
        for members in endpoint_groups(unique_rows(data['rows'])).values():
            row = members[0]
            gate = frozen['folds'][row['fingerprint']]
            if min(row['delta']) < 32 or min(predict(gate, row['features'])) > 0:
                continue
            case = inspect(episodes[row['fingerprint']], row, worker, models['motion'], gate)
            cases.append(case)
            print(case['episode'], case['frame'], case['student_delta'], case['conditional_delta'], flush=True)
    if len(cases) != 6:
        raise ValueError('Expected the six previously missed groups')
    with args.output.open('x') as stream:
        json.dump(dict(frozen=digest(FROZEN), labels=frozen['sources'], cases=cases), stream, allow_nan=False)


if __name__ == '__main__':
    main()
