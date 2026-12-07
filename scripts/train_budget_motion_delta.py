"""Add causal changes in boundary and bullet clearance to the fixed down-turn experiment."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from agent.replay_hrl import HOLD, rebase
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_down_turn_labels import teacher_hits
from scripts.probe_budget_down_turn import DOWN, DIAGONAL, PAIRS, margin
from scripts.train_budget_continuation import student_env
from scripts.train_budget_first_miss import SPLIT, inputs, load_worker, train
from scripts.train_budget_order_pairs import pairs
from scripts.train_budget_ranker import CoverageEnv, StudentEnv
from scripts.train_replay_hrl import BASE, digest, load_capture


CONTROL = Path('runs/hrl-young-down-turn-expanded-001')
PROBE = Path('runs/hrl-young-down-turn-probe-001.json')
# Boundary and bullet clearance at 4, 8, 16 and 32 projected frames.
COLUMNS = (8, 10, 13, 15, 18, 20, 23, 25)


def augment(x, prev):
    current = x[:, COLUMNS]
    delta = np.zeros_like(current) if prev is None else current - prev[:, COLUMNS]
    return np.concatenate((x, delta), axis=1)


class TemporalStudentEnv(StudentEnv):
    def _rank_features(self, obs, prior):
        x = super()._rank_features(obs, prior)
        prev = None if self.frame == self.start else self.previous_features
        result = augment(x, prev)
        self.previous_features = x
        return result


def augment_labels(labels):
    streams = {}
    result = []
    for row in labels:
        key = tuple(row[k] for k in ('source', 'episode', 'start'))
        x = np.asarray(row['features'], np.float32)
        previous = streams.get(key)
        if (previous is None and row['frame'] != row['start']
                or previous is not None and row['frame'] != previous[0] + HOLD):
            raise ValueError('Noncontiguous training decisions')
        result.append(dict(row, features=augment(x, previous[1] if previous else None).tolist()))
        streams[key] = row['frame'], x
    return result


def augment_pairs(old, probe, base, plan):
    origins = defaultdict(dict)
    split = json.loads(SPLIT.read_text())
    for r in old:
        if r.get('winner') is not None:
            origins[r['source'], r['episode'], r['start'], r['delay']][r['frame']] = ('old', r)
    for c in probe['cases']:
        for r in c['rows']:
            if r['winner'] is not None:
                origins[c['source'], c['episode'], c['start'], 0][r['frame']] = (
                    'new', dict(r, base=DOWN, filtered=DIAGONAL))
    worker = load_worker()
    augmented = []
    for source, checksum in split['sources'].items():
        if digest(Path(source)) != checksum:
            raise ValueError('Training capture changed')
        episodes = {e.number: e for e in load_capture(Path(source), plan['worker'], cached_shadow=True)}
        for (s, n, start, delay), targets in origins.items():
            if s != source:
                continue
            anchor = CoverageEnv([episodes[n]], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=start, delay=delay))
            env = student_env(anchor, delay, base)
            prev = None
            while True:
                frame = env.frame
                if frame in targets or frame + HOLD in targets:
                    x, _ = inputs(env, rebase(env.episode.samples[frame].observation, env.position))
                    if frame in targets:
                        group, r = targets[frame]
                        if not np.array_equal(x, r['features']) or not np.array_equal(env.position, r['position']):
                            raise ValueError('Pair prefix differs')
                        if frame != start and prev is None:
                            raise ValueError('Missing previous decision')
                        augmented.append(dict(r, features=augment(x, prev).tolist(), origin_group=group))
                    prev = x
                else:
                    prev = None
                if frame == max(targets):
                    break
                if env.step(0)[2]:
                    raise ValueError('Pair outside baseline path')
    return augmented


def widen(base):
    model = deepcopy(base)
    layer = model.encoder[0]
    extended = nn.Linear(layer.in_features + len(COLUMNS), layer.out_features)
    with torch.no_grad():
        extended.weight.zero_()
        extended.weight[:, :layer.in_features].copy_(layer.weight)
        extended.bias.copy_(layer.bias)
    model.encoder[0] = extended
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    plan = json.loads((CONTROL / 'frozen.json').read_text())
    if any(digest(path) != plan[k] for path, k in [(BASE, 'worker'), (SPLIT, 'split'), (PROBE, 'down_turn_probe'),
           (PAIRS, 'pairs_sha256'), (CONTROL / 'labels.json', 'labels'), (CONTROL / 'student.pt', 'checkpoint')]):
        raise ValueError('Frozen experiment changed')
    parent = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    base = load_student(PREVIOUS, parent['checkpoint'], plan['parent'], plan['inputs'])
    labels = augment_labels(json.loads((CONTROL / 'labels.json').read_text()))
    all_pairs = augment_pairs(json.loads(PAIRS.read_text())['rows'], json.loads(PROBE.read_text()), base, plan)
    previous_folds = json.loads((CONTROL / 'held_pairs.json').read_text())['folds']
    initial = widen(base)
    def fit(rows):
        examples, conflicts = pairs(rows)
        if conflicts:
            raise ValueError('Conflicting labels')
        model, counts = train(initial, labels, examples, weight_inputs=plan['inputs'])
        if counts != plan['distinct']:
            raise ValueError('Training row weights changed')
        return model, len(examples[1])
    teachers = [r for r in labels if r.get('preference') == 'teacher']
    folds = []
    for prior in previous_folds:
        def held(r):
            return r['origin_group'] == 'new' and (r['source'], r['episode']) == (prior['source'], prior['episode'])
        test = {r['frame']: r for r in all_pairs if held(r)}
        model, size = fit([r for r in all_pairs if not held(r)])
        if size != prior['fit_pairs'] or len(test) != len(prior['decisions']):
            raise ValueError('Pair split differs')
        decisions = []
        for d in prior['decisions']:
            r = test[d['frame']]
            if r['winner'] != d['winner']:
                raise ValueError('Held target differs')
            decisions.append(dict(frame=r['frame'], winner=r['winner'], control=d['expanded'],
                                  temporal=margin(model, torch.tensor(r['features']))))
        folds.append(dict(source=prior['source'], episode=prior['episode'], decisions=decisions))
    model, size = fit(all_pairs)
    if size != plan['expanded_pairs']:
        raise ValueError('Pooled labels differ')
    out.mkdir(exist_ok=False)
    labels_path = out / 'labels.json'
    labels_path.write_text(json.dumps(labels, allow_nan=False))
    checkpoint = out / 'student.pt'
    torch.save(model.state_dict(), checkpoint)
    plan.update(checkpoint=digest(checkpoint), labels=digest(labels_path), delta_columns=COLUMNS,
                control_plan=digest(CONTROL / 'frozen.json'), candidate_inputs=initial.encoder[0].in_features)
    (out / 'frozen.json').write_text(json.dumps(plan, indent=2))
    (out / 'held_pairs.json').write_text(json.dumps(dict(folds=folds, teacher_hits=teacher_hits(model, teachers),
                                                         size=size), indent=2))


if __name__ == '__main__':
    main()
