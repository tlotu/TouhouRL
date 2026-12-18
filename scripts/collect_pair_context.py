"""Rebuild causal right/idle features at the archived paired-label visits."""
import argparse
from pathlib import Path

import numpy as np
import torch

from agent.replay_hrl import HOLD
from scripts.balance_pair_supervision import LABELS, SOURCES
from scripts.check_fixed_pair_labels import choose, inputs
from scripts.label_fixed_pair_delays import (
    LabelAudit, MOTION, OUT, REFERENCE, anchor_at, digest, fingerprint, load_capture,
    load_nets, load_worker, prepare, read, save, selected,
)


def context(x, geometry, previous, prior_geometry):
    fields = inputs(x, geometry[0], geometry[3])
    # The scorer already encodes the belief over applied and pending directions.
    fields.extend(x[:, 3].tolist())
    fields.extend(x[:, 7].tolist())
    fields.append(float(previous is not None))
    for action in (0, 3):
        gap, ttc = geometry[action]
        old_gap, old_ttc = prior_geometry.get(action, (gap, ttc))
        fields.extend([float(action in prior_geometry), gap-old_gap, ttc-old_ttc])
        # Projected clearance to bullets and active or imminent lasers, in 32 px units.
        for offset in (13, 18):
            current = x[action, offset+2:offset+5]
            before = previous[action, offset+2:offset+5] if previous is not None else current
            fields.extend([float(current[:2].min()-before[:2].min()), float(current[2]-before[2])])
    return fields


class ContextOrder(LabelAudit):
    coef = None

    def _probe_inputs(self, geometry, prior_geometry):
        return context(self.student_input, geometry, self.previous_input, prior_geometry)

    def _probe_scores(self, x):
        return x[:len(self.coef)] @ self.coef + self.intercept

    def _rank_features(self, obs, prior):
        self.previous_input = None if self.frame == self.start else self.previous_features
        return super()._rank_features(obs, prior)

    def _select(self, geometry, details):
        original = super()._select(geometry, details)
        if set(geometry) != {0, 3}:
            return original
        previous = self.audit[-1] if self.audit else None
        if previous and previous['frame'] + HOLD != self.frame:
            raise ValueError('Nonadjacent decision history')
        prior_geometry = previous.get('geometry', {}) if previous else {}
        x = self._probe_inputs(geometry, prior_geometry)
        details['context'] = x
        if self.coef is None:
            return original
        scores = self._probe_scores(x)
        action = choose(scores, original)
        details.update(proposed=action, changed=action != original, scores=scores.tolist())
        return action


def collect(ep, archive, worker, parent):
    records = {}
    for c in archive['paths']:
        env = prepare(anchor_at(ep, worker, c), parent, None, c['delay'], env_class=ContextOrder)
        visits = {archive['roots'][i]['frame']:i for i in c['visits']}
        while True:
            if env.frame in visits:
                idx = visits.pop(env.frame)
                root = archive['roots'][idx]
                np.testing.assert_array_equal(env.student_input, root['features'])
                if selected(env) != root['parent'] or env.position.tolist() != root['position']:
                    raise ValueError('Label root differs')
                features = env.audit[-1]['context']
                if idx in records:
                    np.testing.assert_array_equal(records[idx], features)
                records[idx] = features
            _, _, done, _, info = env.step(0)
            if done:
                break
        if visits or env.frame != c['end'] or info['outcome'] != c['outcome']:
            raise ValueError('Label trajectory differs')
    return [records[i] for i in range(len(archive['roots']))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=SOURCES)
    name = parser.parse_args().source
    torch.set_num_threads(1)
    path = OUT/f'paired-labels-{name}.json'
    if digest(path) != read(LABELS)['sources'][name]:
        raise ValueError('Training labels changed')
    labels = read(path)
    capture = Path(labels['source'])
    if digest(capture) != labels['capture'] or labels['reference'] != digest(REFERENCE):
        raise ValueError('Training source differs')
    by_id = {e['fingerprint']:e for e in labels['episodes']}
    parent, worker = load_nets()['parent'], load_worker()
    rows = {}
    for ep in load_capture(capture, read(MOTION/'frozen.json')['worker'], cached_shadow=True):
        key = fingerprint(ep)
        if key in by_id:
            rows[key] = collect(ep, by_id[key], worker, parent)
            print(name, ep.number, len(rows[key]), flush=True)
    if rows.keys() != by_id.keys():
        raise ValueError('Incomplete training set')
    save(OUT/f'context-inputs-{name}.json', dict(labels=digest(path), features=rows))


if __name__ == '__main__':
    main()
