"""Compare causal score and motion signals on the frozen departure labels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from scripts.collect_idle_departures import FIELDS, REFERENCE
from scripts.compare_verified_order import (CoverageEnv, GeometryAudit, MOTION, fingerprint,
                                           load_capture, load_models, load_worker, rollout, summarize)
from scripts.evaluate_idle_departure_gate import CONTEXT_FIELDS, ContextOrder
from scripts.train_idle_departure_gate import GAIN_CAP, RIDGE, fit, predict
from scripts.train_replay_hrl import digest


class ContextAudit(ContextOrder):
    rerank = False

    def _select(self, geometry, details):
        first = GeometryAudit._select(self, geometry, details)
        move = details['proposed']
        if first == 0 and move != 0:
            details['features'] = self._gate_features(geometry, move, details)
        return first


def collect(parent, reference):
    targets = defaultdict(dict)
    examples = {}
    for label_path, checksum in parent['labels'].items():
        path = Path(label_path)
        if digest(path) != checksum:
            raise ValueError('Archived labels changed')
        for row in json.loads(path.read_text())['rows']:
            key = (row['fingerprint'], row['frame'], row['move'], tuple(row['features']), tuple(row['delta']))
            examples.setdefault(key, dict(row, contexts=[]))
            for start, delay in row['origins']:
                targets[row['source'], row['episode'], start, delay][row['frame']] = key

    models, hashes = load_models()
    worker = load_worker()
    plan = json.loads((MOTION / 'frozen.json').read_text())
    if parent['model'] != hashes['motion'] or parent['reference'] != digest(REFERENCE):
        raise ValueError('Training reference changed')
    for source, checksum in reference['sources'].items():
        path = Path(source)
        if digest(path) != checksum:
            raise ValueError('Training capture changed')
        episodes = {e.number: e for e in load_capture(path, plan['worker'], cached_shadow=True)}
        for c in reference['cases']:
            if c['source'] != source:
                continue
            ep = episodes[c['episode']]
            wanted = targets.pop((source, ep.number, c['start'], c['delay']), {})
            if not wanted:
                continue
            anchor = CoverageEnv([ep], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=c['start'], delay=c['delay']))
            run = rollout(anchor, c['delay'], models['motion'], env_class=ContextAudit)
            if summarize(run) != c['baseline']:
                raise ValueError('Original trajectory changed')
            episode_id = fingerprint(ep)
            for d in run['decisions']:
                key = wanted.pop(d['frame'], None)
                if key is None:
                    continue
                if (episode_id != key[0] or d['proposed'] != key[2]
                        or tuple(d['features'][:len(FIELDS)]) != key[3]):
                    raise ValueError('Departure features differ from the labeled state')
                examples[key]['contexts'].append(dict(start=c['start'], delay=c['delay'],
                                                      extra=d['features'][len(FIELDS):]))
            if wanted:
                raise ValueError('Missing decision')
    if targets or any(not r['contexts'] for r in examples.values()):
        raise ValueError('Missing training origins')
    return list(examples.values())


def compare(rows, parent, columns):
    fields = FIELDS + [CONTEXT_FIELDS[i] for i in columns]
    samples = []
    for row in rows:
        # Preserve the original sample count even if two prefixes shared the old label key.
        ctx = min(row['contexts'], key=lambda c: (c['start'], c['delay']))
        samples.append(dict(row, features=row['features'] + [ctx['extra'][i] for i in columns]))
    predictions, folds = [], {}
    counts = {k: Counter() for k in ('accept', 'reject')}
    for ep in parent['folds']:
        gate = fit([r for r in samples if r['fingerprint'] != ep])
        folds[ep] = gate
        for r in samples:
            if r['fingerprint'] != ep:
                continue
            values = predict(gate, r['features'])
            move = bool(min(values) > 0)
            a, b = r['delta']
            kind = ('tie' if a == b == 0 else 'benefit' if min(a, b) >= 0
                    else 'harm' if max(a, b) <= 0 else 'mixed')
            counts['accept' if move else 'reject'][kind] += 1
            predictions.append(dict(source=r['source'], episode=r['episode'], frame=r['frame'],
                                    delta=r['delta'], predicted=values.tolist(), move=move))
    return dict(fields=fields, folds=folds, gate=fit(samples), predictions=predictions, counts=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    parent = json.loads(args.parent.read_text())
    if (parent['fields'], parent['gain_cap'], parent['ridge']) != (FIELDS, GAIN_CAP, RIDGE):
        raise ValueError('Control settings differ')
    rows = collect(parent, json.loads(REFERENCE.read_text()))
    arms = {name: compare(rows, parent, indices) for name, indices in
            [('control', []), ('margin', [0]), ('motion', [1, 2, 3, 4]), ('combined', range(5))]}
    old = parent['predictions']
    control = arms['control']['predictions']
    if (len(old) != len(control) or any(any(a[k] != b[k] for k in ('source', 'episode', 'frame', 'delta', 'move'))
                                        or not np.allclose(a['predicted'], b['predicted'])
                                        for a, b in zip(old, control))):
        raise ValueError('Held-out control differs')
    combined = arms.pop('combined')
    for k, v in {**arms, 'combined': combined}.items():
        print(k, v['counts'])
    with args.output.open('x') as stream:
        json.dump(dict(**combined, ablations=arms, samples=rows, model=parent['model'],
                       parent=digest(args.parent), reference=digest(REFERENCE), gain_cap=GAIN_CAP,
                       ridge=RIDGE), stream, allow_nan=False)


if __name__ == '__main__':
    main()
