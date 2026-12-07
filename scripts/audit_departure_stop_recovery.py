"""Test each verified omission once at the archived conditional departure stops."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch

from scripts.audit_departure_handoffs import FROZEN, branch_status, forced_continuation, restore_root
from scripts.compare_verified_order import MOTION, fingerprint, load_capture, load_models, load_worker
from scripts.evaluate_idle_departure_gate import DepartureOrder
from scripts.expand_idle_departure_gate import validate
from scripts.train_replay_hrl import digest


HANDOFF = Path('runs/hrl-young-idle-handoff-001.json')


class RankedDeparture(DepartureOrder):
    def _rank_scored(self, scores, features, allowed):
        top, details = super()._rank_scored(scores, features, allowed)
        self.full_ranking = sorted(allowed, key=lambda a: (-scores[a], a))
        if self.full_ranking[:2] != top:
            raise ValueError('Logged ranking differs from executed shortlist')
        return top, details


def stop_state(stop):
    belief = sorted(stop.belief, key=lambda q: (q.requested, q.applied, q.pending))
    return dict(ranking=stop.full_ranking, buffer=asdict(stop.buffer), belief=[asdict(q) for q in belief],
                previous_features_sha256=hashlib.sha256(stop.previous_features.tobytes()).hexdigest())


def trial_stop(root, delay, gate, departure, expected, *, replace_backup):
    stop, outcome = forced_continuation(root, departure, delay, gate, conditional_class=RankedDeparture)
    status = branch_status(stop, root.frame, outcome)
    if status != expected or outcome != 'no_verified_route' or not status['other_verified']:
        raise ValueError('Original stop or verified alternatives changed')
    ranking = stop.full_ranking
    trials = []
    for action in status['other_verified']:
        end, reason = forced_continuation(stop, action, delay, replace_backup=replace_backup)
        next_status = branch_status(end, stop.frame, reason)
        history = end.history[len(stop.history):]
        if (not history or history[0]['frame'] != stop.frame or history[0]['request'] != action
                or any(len(d['shortlist']) > 2 or d['checked'] > 20 for d in end.audit[len(stop.audit):])):
            raise ValueError('Forced hold or subsequent search budget differs')
        trials.append(dict(action=action, rank=ranking.index(action) + 1, **next_status))
    return dict(delay=delay, stop=status, trials=trials, **stop_state(stop))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--single-action-control', action='store_true',
                        help='Verify the forced direction alone at the intervention')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    handoff = json.loads(HANDOFF.read_text())
    frozen = json.loads(FROZEN.read_text())
    models, hashes = load_models()
    if (handoff['frozen'] != digest(FROZEN) or handoff['labels'] != frozen['sources']
            or frozen['model'] != hashes['motion']):
        raise ValueError('Frozen handoff inputs changed')
    worker = load_worker()
    plan = json.loads((MOTION / 'frozen.json').read_text())
    records = []
    for name, checksum in frozen['sources'].items():
        path = Path(name)
        if digest(path) != checksum:
            raise ValueError('Training labels changed')
        labels = json.loads(path.read_text())
        validate(labels, hashes['motion'])
        eps = {fingerprint(ep): ep for ep in load_capture(Path(labels['source']), plan['worker'],
                                                          include_legacy_shadows=True)}
        for case in handoff['cases']:
            if case['source'] != labels['source']:
                continue
            h = case['fingerprint']
            rows = [r for r in labels['rows'] if r['fingerprint'] == h and r['frame'] == case['frame']
                    and r['move'] == case['move'] and min(r['origins']) == case['origin']]
            if len(rows) != 1:
                raise ValueError('Missing or ambiguous labeled decision')
            root = restore_root(eps[h], rows[0], worker, models['motion'])
            archived_buffer = dict(case['buffer'], pending=tuple(case['buffer']['pending']))
            if root.position.tolist() != case['position'] or asdict(root.buffer) != archived_buffer:
                raise ValueError('Original departure state changed')
            for b in case['branches']:
                if b['action'] != case['move']:
                    continue
                rec = trial_stop(root, b['delay'], frozen['folds'][h], case['move'], b['conditional'],
                                 replace_backup=not args.single_action_control)
                records.append(dict(source=case['source'], episode=case['episode'], fingerprint=h,
                                    departure_frame=root.frame, origin=case['origin'], move=case['move'], **rec))
                print(root.frame, rec['delay'], rec['stop']['end'], [(t['action'],t['end']) for t in rec['trials']], flush=True)
    if len(records) != 12:
        raise ValueError('Missing archived stops')
    with args.output.open('x') as stream:
        json.dump(dict(handoff=digest(HANDOFF), frozen=digest(FROZEN), records=records), stream, allow_nan=False)


if __name__ == '__main__':
    main()
