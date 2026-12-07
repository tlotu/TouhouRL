"""Predict two delay-specific continuation gains and hold out complete training episodes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.collect_idle_departures import FIELDS, REFERENCE
from scripts.train_replay_hrl import digest


GAIN_CAP = 128
RIDGE = .25


def fit(rows):
    x = np.array([r['features'] for r in rows], dtype=float)
    y = np.clip([r['delta'] for r in rows], -GAIN_CAP, GAIN_CAP)
    counts = Counter(r['fingerprint'] for r in rows)
    w = np.array([1 / (len(counts) * counts[r['fingerprint']]) for r in rows])
    return weighted_ridge(x, y, w)


def weighted_ridge(x, y, w):
    """Fit one or more output columns with normalized sample weights."""
    center = w @ x
    scale = np.sqrt(w @ ((x - center) ** 2))
    scale[scale < 1e-8] = 1.
    z = (x - center) / scale
    intercept = w @ y
    coef = np.linalg.solve((z.T * w) @ z + RIDGE * np.eye(x.shape[1]), (z.T * w) @ (y - intercept))
    slopes = coef / scale[:, None]
    return dict(intercept=(intercept - center @ slopes).tolist(), slopes=slopes.tolist())


def predict(gate, x):
    return np.asarray(x) @ gate['slopes'] + gate['intercept']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    ref = json.loads(REFERENCE.read_text())
    examples, origins, sources = {}, set(), set()
    for path in args.labels:
        data = json.loads(path.read_text())
        if (data['reference'] != digest(REFERENCE) or data['fields'] != FIELDS
                or data['model'] != ref['model']):
            raise ValueError('Label sources differ')
        for v in data['visited']:
            origin = (data['source'], v['episode'], v['start'], v['delay'])
            if origin in origins:
                raise ValueError('Repeated collection trajectory')
            origins.add(origin)
        for r in data['rows']:
            key = (r['fingerprint'], r['frame'], r['move'], tuple(r['features']), tuple(r['delta']))
            examples[key] = r
        sources.add(data['source'])
    rows = list(examples.values())
    expected = {(c['source'], c['episode'], c['start'], c['delay']) for c in ref['cases']}
    if (sources != set(ref['sources']) or origins != expected or not rows
            or any(r['fingerprint'] not in ref['episodes'] for r in rows)):
        raise ValueError('Training episode mismatch')
    folds, predictions = {}, []
    for ep in ref['episodes']:
        gate = fit([r for r in rows if r['fingerprint'] != ep])
        folds[ep] = gate
        for r in rows:
            if r['fingerprint'] != ep:
                continue
            pred = predict(gate, r['features'])
            predictions.append(dict(source=r['source'], episode=r['episode'], frame=r['frame'],
                                    delta=r['delta'], predicted=pred.tolist(), move=bool(min(pred) > 0)))
    with args.output.open('x') as stream:
        json.dump(dict(model=ref['model'], fields=FIELDS, labels={str(p): digest(p) for p in args.labels},
                       reference=digest(REFERENCE), gain_cap=GAIN_CAP, ridge=RIDGE, gate=fit(rows),
                       folds=folds, predictions=predictions), stream, allow_nan=False)


if __name__ == '__main__':
    main()
