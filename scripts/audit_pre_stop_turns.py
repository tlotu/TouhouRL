"""Try one verified change of direction at fixed offsets before the first failed shortlist."""
import argparse
import json
from pathlib import Path

import torch

from scripts.audit_departure_handoffs import branch_status, forced_continuation, restore_root, start_forced_hold
from scripts.audit_departure_stop_recovery import RankedDeparture, stop_state
from scripts.audit_second_stop_recovery import FROZEN, LABELS, PARENT, load_timing_episode
from scripts.evaluate_replay_budget import small_search
from scripts.train_replay_hrl import digest


PREVIOUS = Path('runs/hrl-young-departure-second-stop-001.json')
OFFSETS = (8, 16, 32)


def probe(env, actions, original, stop):
    results = []
    for action in sorted(actions):
        end, reason = forced_continuation(env, action, env.fixed_delay)
        status = branch_status(end, env.frame, reason)
        first = end.history[len(env.history)]
        if (first['frame'] != env.frame or first['request'] != action
                or any(len(d['shortlist']) > 2 or d['checked'] > 20 for d in end.audit[len(env.audit):])):
            raise ValueError('One-hold intervention or continuation budget changed')
        results.append(dict(action=action, rank=env.full_ranking.index(action) + 1, **status))
        if action == original and (status['end'], status['position'], status['outcome']) != (
                stop['end'], stop['position'], stop['outcome']):
            raise ValueError('Original action failed to reproduce the matched stop')
    return results


def evaluate(ep, records, labels, model, worker, gate, *, probe_state=probe):
    states, indices, paths = [], {}, []
    for record in records:
        row, = (r for r in labels if r['fingerprint'] == record['fingerprint']
                and r['frame'] == record['departure_frame'] and r['move'] == record['move']
                and min(r['origins']) == record['origin'])
        root = restore_root(ep, row, worker, model)
        env = start_forced_hold(root, record['move'], record['delay'], gate, conditional_class=RankedDeparture)
        stop = record['stop']
        selected = {}
        while True:
            offset = stop['end'] - env.frame
            if offset in OFFSETS:
                original = env.choices[0].route.actions[0]
                actions = set()
                small_search(env.scene, env.belief, env.full_ranking, 2, verified=actions)
                if original not in actions:
                    raise ValueError('Selected action did not independently verify')
                physical = dict(frame=env.frame, position=env.position.tolist(), delay=env.fixed_delay,
                                original=original, **stop_state(env))
                key = json.dumps(physical, sort_keys=True)
                if key not in indices:
                    trials = probe_state(env, actions, original, stop)
                    indices[key] = len(states)
                    states.append(dict(**physical, trials=trials))
                trials = states[indices[key]]['trials']
                control, = (t for t in trials if t['action'] == original)
                if ({t['action'] for t in trials} != actions or control['end'] != stop['end']
                        or control['position'] != stop['position'] or control['outcome'] != stop['outcome']):
                    raise ValueError('Merged prefixes differ on feasible actions or control outcome')
                selected[offset] = indices[key]
            _, _, done, _, info = env.step(0)
            if done:
                break
        if set(selected) != set(OFFSETS) or branch_status(env, root.frame, info['outcome']) != stop:
            raise ValueError('Offset missing or original trajectory changed')
        paths.append(dict(departure=root.frame, origin=record['origin'], delay=env.fixed_delay,
                          stop=stop['end'], states=selected))
        print(root.frame, env.fixed_delay, stop['end'], len(states), flush=True)
    return states, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    previous = json.loads(PREVIOUS.read_text())
    if (previous['parent'] != digest(PARENT) or previous['frozen'] != digest(FROZEN)
            or previous['labels'] != digest(LABELS)):
        raise ValueError('Earlier intervention experiment changed')
    inputs = load_timing_episode()
    states, paths = evaluate(*inputs)
    with args.output.open('x') as stream:
        json.dump(dict(previous=digest(PREVIOUS), episode=previous['episode'], trace_end=inputs[0].end,
                       prior_best=max(p['two'] for p in previous['paths']), offsets=OFFSETS,
                       states=states, paths=paths), stream, allow_nan=False)


if __name__ == '__main__':
    main()
