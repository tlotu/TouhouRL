"""Measure the best reachable endpoint with two backup substitutions on timing episode three."""
import argparse
import json
from pathlib import Path

import torch

from scripts.audit_departure_handoffs import FROZEN, branch_status, forced_continuation, restore_root
from scripts.audit_departure_stop_recovery import HANDOFF, RankedDeparture, stop_state
from scripts.compare_verified_order import MOTION, fingerprint, load_capture, load_models, load_worker
from scripts.expand_idle_departure_gate import validate
from scripts.train_replay_hrl import digest


PARENT = Path('runs/hrl-young-departure-stop-recovery-pair-001.json')
LABELS = Path('runs/hrl-young-idle-legacy-timing-001.json')


def replace_once(stop, action):
    end, reason = forced_continuation(stop, action, stop.fixed_delay, replace_backup=True)
    first = end.history[len(stop.history)]
    if (first['frame'] != stop.frame or first['request'] != action
            or any(len(d['shortlist']) > 2 or d['checked'] > 20 for d in end.audit[len(stop.audit):])):
        raise ValueError('Substitution or continuation exceeded its contract')
    return end, branch_status(end, stop.frame, reason)


def evaluate(ep, records, labels, model, worker, gate):
    states, index, paths = [], {}, []
    for record in records:
        rows = [r for r in labels if r['fingerprint'] == record['fingerprint']
                and r['frame'] == record['departure_frame'] and r['move'] == record['move']
                and min(r['origins']) == record['origin']]
        if len(rows) != 1:
            raise ValueError('Missing or ambiguous starting state')
        root = restore_root(ep, rows[0], worker, model)
        delay = record['delay']
        first, reason = forced_continuation(root, record['move'], delay, gate, conditional_class=RankedDeparture)
        first_state = stop_state(first)
        if (branch_status(first, root.frame, reason) != record['stop'] or
                any(json.dumps(v, sort_keys=True) != json.dumps(record[k], sort_keys=True)
                    for k, v in first_state.items())):
            raise ValueError('Original stop differs')
        expected_actions = [t['action'] for t in record['trials']]
        if expected_actions != record['stop']['other_verified']:
            raise ValueError('Missing first substitution')
        choices = []
        for old in record['trials']:
            action = old['action']
            second, status = replace_once(first, action)
            if (dict(action=action, rank=first.full_ranking.index(action) + 1, **status) != old
                    or status['outcome'] != 'no_verified_route'):
                raise ValueError('First substitution did not reproduce its archived stop')
            physical = dict(episode=record['fingerprint'], frame=second.frame, position=second.position.tolist(),
                            delay=delay, **stop_state(second))
            key = json.dumps(physical, sort_keys=True)
            if key not in index:
                trials = []
                for backup in status['other_verified']:
                    _, result = replace_once(second, backup)
                    trials.append(dict(action=backup, rank=second.full_ranking.index(backup) + 1, **result))
                index[key] = len(states)
                states.append(dict(**physical, trials=trials))
            entry = states[index[key]]
            if [t['action'] for t in entry['trials']] != status['other_verified']:
                raise ValueError('Merged states disagree on available directions')
            choices.append(dict(first_action=action, next_state=index[key]))
        one = max(t['end'] for t in record['trials'])
        two = max(max([s['frame'], *(t['end'] for t in s['trials'])])
                  for s in (states[c['next_state']] for c in choices))
        paths.append(dict(departure=root.frame, origin=record['origin'], delay=delay, start=first.frame,
                          one=one, two=two, choices=choices))
    return states, paths


def load_timing_episode():
    parent = json.loads(PARENT.read_text())
    frozen = json.loads(FROZEN.read_text())
    labels = json.loads(LABELS.read_text())
    models, hashes = load_models()
    if (parent['frozen'] != digest(FROZEN) or parent['handoff'] != digest(HANDOFF)
            or frozen['sources'][str(LABELS)] != digest(LABELS) or hashes['motion'] != frozen['model']):
        raise ValueError('Frozen comparison changed')
    validate(labels, hashes['motion'])
    records = [r for r in parent['records'] if r['source'] == labels['source'] and r['episode'] == 3]
    if len(records) != 8 or sum(len(r['trials']) for r in records) != 39:
        raise ValueError('Archived cohort differs')
    plan = json.loads((MOTION / 'frozen.json').read_text())
    ep, = (e for e in load_capture(Path(labels['source']), plan['worker'], include_legacy_shadows=True)
           if e.number == 3)
    h = fingerprint(ep)
    if any(r['fingerprint'] != h for r in records):
        raise ValueError('Episode changed')
    return ep, records, labels['rows'], models['motion'], load_worker(), frozen['folds'][h]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    inputs = load_timing_episode()
    ep = inputs[0]
    states, paths = evaluate(*inputs)
    with args.output.open('x') as stream:
        json.dump(dict(parent=digest(PARENT), frozen=digest(FROZEN), labels=digest(LABELS),
                       episode=fingerprint(ep), trace_end=ep.end, states=states, paths=paths), stream, allow_nan=False)


if __name__ == '__main__':
    main()
