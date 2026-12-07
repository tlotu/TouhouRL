"""Compare conditional and always-veto departure rules with matched archived controls."""
import argparse
import json
from pathlib import Path

import torch

from scripts.collect_idle_departures import FIELDS, REFERENCE, features
from scripts.compare_verified_order import (FRESH, MOTION, PRIOR_SHADOW, GeometryOrder, CoverageEnv,
                                           fingerprint, load_capture, load_models, load_worker, rollout, summarize)
from scripts.train_idle_departure_gate import predict
from scripts.train_replay_hrl import digest
from scripts.train_budget_motion_delta import COLUMNS


CONTEXT_FIELDS = ['idle_score_margin', 'idle_boundary_change_8', 'idle_bullet_change_8',
                  'relative_boundary_change_8', 'relative_bullet_change_8']


class DepartureOrder(GeometryOrder):
    gate = None

    def _gate_features(self, geometry, move, details):
        return features(geometry, move, self.belief)

    def _select(self, geometry, details):
        proposed = super()._select(geometry, details)
        if details['first'] != 0 or proposed == 0:
            return proposed
        accept = False
        if self.gate is not None:
            values = predict(self.gate, self._gate_features(geometry, proposed, details))
            accept = min(values) > 0
        details['departure_accepted'] = bool(accept)
        details['proposed'] = proposed if accept else 0
        return details['proposed']


class ContextOrder(DepartureOrder):
    def _rank_scored(self, scores, features, allowed):
        self.student_scores = scores
        self.clearance_changes = features[:, -len(COLUMNS):]
        return super()._rank_scored(scores, features, allowed)

    def _gate_features(self, geometry, move, details):
        idle = self.clearance_changes[0, 2:4]
        relative = self.clearance_changes[move, 2:4] - idle
        margin = float(self.student_scores[0] - self.student_scores[move])
        return super()._gate_features(geometry, move, details) + [margin, *idle.tolist(), *relative.tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gate', type=Path)
    parser.add_argument('group', choices=['training', 'development', 'archive', 'fresh'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    gate = json.loads(args.gate.read_text())
    models, hashes = load_models()
    plan = json.loads((MOTION / 'frozen.json').read_text())
    reference = Path(f'runs/hrl-young-movement-order-{args.group}-001.json')
    ref = json.loads(reference.read_text())
    if (ref['model'] != hashes['motion'] or gate['model'] != ref['model'] or gate['fields'] not in (FIELDS, FIELDS + CONTEXT_FIELDS)
            or gate['reference'] != digest(REFERENCE)):
        raise ValueError('Frozen comparison differs')
    worker = load_worker()
    rows = []
    for source, checksum in ref['sources'].items():
        path = Path(source)
        if digest(path) != checksum:
            raise ValueError('Capture changed')
        kwargs = dict(cached_shadow=args.group in ('training', 'development'))
        if path in (FRESH, PRIOR_SHADOW):
            kwargs = dict(budget_student=hashes['motion' if path == FRESH else 'original'])
        for ep in load_capture(path, plan['worker'], **kwargs):
            cases = [c for c in ref['cases'] if c['source'] == source and c['episode'] == ep.number]
            if not cases:
                continue
            h = fingerprint(ep)
            if h not in ref['episodes'] or (h in gate['folds']) != (args.group == 'training'):
                raise ValueError('Training split differs')
            parent = ContextOrder if gate['fields'] == FIELDS + CONTEXT_FIELDS else DepartureOrder
            class Conditional(parent):
                pass
            Conditional.gate = gate['folds'][h] if args.group == 'training' else gate['gate']
            for c in cases:
                anchor = CoverageEnv([ep], worker, verify=True)
                anchor.reset(seed=0, options=dict(episode=0, frame=c['start'], delay=c['delay']))
                results = {k: c[k] for k in ('source', 'episode', 'start', 'delay', 'baseline', 'unrestricted')}
                results['movement_only'] = c['geometry']
                for name, cls in [('never_depart', DepartureOrder), ('conditional', Conditional)]:
                    run = rollout(anchor, c['delay'], models['motion'], env_class=cls)
                    counts = summarize(run)
                    flags = [d['departure_accepted'] for d in run['decisions'] if 'departure_accepted' in d]
                    counts.update(eligible=len(flags), accepted=sum(flags))
                    if not flags and any(counts[k] != c['unrestricted'][k] for k in ('end', 'outcome')):
                        raise ValueError('Changed outcome without a departure decision')
                    results[name] = counts
                if not results['conditional']['accepted'] and results['conditional']['end'] != results['never_depart']['end']:
                    raise ValueError('Gate changed path without accepting a departure')
                rows.append(results)
            print(path.stem, ep.number, len(rows), flush=True)
    if len(rows) != len(ref['cases']):
        raise ValueError('Missing cases')
    with args.output.open('x') as stream:
        json.dump(dict(group=args.group, reference=digest(reference), gate=digest(args.gate), rows=rows),
                  stream, allow_nan=False)


if __name__ == '__main__':
    main()
