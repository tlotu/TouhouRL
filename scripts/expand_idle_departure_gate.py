"""Fit on archival training episodes and test a frozen gate on a new capture."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from scripts.collect_added_departures import CAPTURES, FIELDS, LIVE, protected_hashes
from scripts.compare_verified_order import CoverageEnv, MOTION, fingerprint, load_models, load_worker, rollout, summarize
from scripts.evaluate_idle_departure_gate import DepartureOrder
from scripts.train_idle_departure_gate import GAIN_CAP, RIDGE, fit, predict
from scripts.train_replay_hrl import TRAIN, digest, load_capture


CONTROL = Path('runs/hrl-young-idle-gate-001.json')
ORIGINAL_ROWS = Path('runs/hrl-young-idle-context-001.json')


def unique_rows(rows):
    unique = {}
    for r in rows:
        key = (r['fingerprint'], r['frame'], r['move'], tuple(r['features']), tuple(r['delta']))
        unique[key] = r
    return list(unique.values())


def validate(data, model):
    if (data['model'] != model or data['fields'] != FIELDS
            or digest(Path(data['source'])) != data['sha256']
            or any(data['episodes'][str(r['episode'])] != r['fingerprint'] for r in data['rows'])):
        raise ValueError('Capture labels differ from reference')


def train(files):
    base = json.loads(CONTROL.read_text())
    original = json.loads(ORIGINAL_ROWS.read_text())
    if (original['parent'] != digest(CONTROL) or base['gain_cap'] != GAIN_CAP or base['ridge'] != RIDGE
            or base['fields'] != FIELDS):
        raise ValueError('Base regression settings changed')
    old = original['samples']
    refit = fit(old)
    if any(not np.allclose(refit[k], base['gate'][k]) for k in refit):
        raise ValueError('Original fit did not reproduce')
    seen = protected_hashes()
    added, ids, sources = [], [], []
    for path in files:
        data = json.loads(path.read_text())
        validate(data, base['model'])
        episodes = list(data['episodes'].values())
        if seen.intersection(episodes) or len(set(episodes)) != len(episodes):
            raise ValueError('Episode overlap')
        seen.update(episodes)
        ids.extend(episodes)
        added.extend(unique_rows(data['rows']))
        sources.append(Path(data['source']))
    if sorted(sources) != sorted(TRAIN):
        raise ValueError('Only the two original training archives may be added')
    rows = old + added
    return dict(control=digest(CONTROL), original_rows=digest(ORIGINAL_ROWS), model=base['model'],
                sources={str(p): digest(p) for p in files}, fields=FIELDS, gain_cap=GAIN_CAP, ridge=RIDGE,
                old_labels=len(old), added_labels=len(added), gate=fit(rows),
                folds={ep: fit([r for r in rows if r['fingerprint'] != ep]) for ep in ids})


def evaluate(frozen, path, *, comparator=CONTROL):
    data = json.loads(path.read_text())
    base = json.loads(comparator.read_text())
    models, hashes = load_models()
    validate(data, hashes['motion'])
    if frozen['control'] != digest(comparator) or frozen['model'] != hashes['motion']:
        raise ValueError('Frozen model differs')
    source = Path(data['source'])
    live = source == LIVE
    if not live and frozen['sources'].get(str(path)) != digest(path):
        raise ValueError('Archive not in training plan')
    if live and (set(data['episodes'].values()) & (set(frozen['folds']) | protected_hashes())):
        raise ValueError('New capture overlaps training or historical evaluation')
    worker = load_worker()
    kwargs = dict(budget_student=hashes['motion']) if live else {}
    if source in CAPTURES:
        kwargs = dict(include_legacy_shadows=True)
    plan = json.loads((MOTION / 'frozen.json').read_text())
    records, points = [], []
    for ep in load_capture(source, plan['worker'], **kwargs):
        h = fingerprint(ep)
        if data['episodes'][str(ep.number)] != h:
            raise ValueError('Episode mismatch')
        expanded = frozen['gate'] if live else frozen['folds'][h]
        gates = {'original': base['gate'], 'expanded': expanded}
        for r in unique_rows([r for r in data['rows'] if r['fingerprint'] == h]):
            decisions = {k: bool(min(predict(g, r['features'])) > 0) for k, g in gates.items()}
            points.append(dict(episode=ep.number, frame=r['frame'], delta=r['delta'], **decisions))
        for c in data['visited']:
            if c['episode'] != ep.number:
                continue
            anchor = CoverageEnv([ep], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=c['start'], delay=c['delay']))
            record = dict(episode=ep.number, start=c['start'], delay=c['delay'], baseline=c['baseline'])
            for name, gate in gates.items():
                class Conditional(DepartureOrder):
                    pass
                Conditional.gate = gate
                record[name] = summarize(rollout(anchor, c['delay'], models['motion'], env_class=Conditional))
            records.append(record)
    if len(records) != len(data['visited']):
        raise ValueError('Incomplete paired evaluation')
    counts = {}
    for k in ('original', 'expanded'):
        clear, strong = Counter(), Counter()
        for r in points:
            a,b = r['delta']
            if max(a,b) == min(a,b) == 0 or a*b < 0:
                continue
            desired = max(a,b) > 0
            key = ('move' if desired else 'stay') + ('_correct' if r[k] == desired else '_wrong')
            clear[key] += 1
            if min(abs(a), abs(b)) >= 32:
                strong[key] += 1
        counts[k] = dict(clear=clear, strong=strong, endpoints=sum(r[k]['outcome']=='trace_end' for r in records),
                         frames=sum(r[k]['frames'] for r in records))
    return dict(source=data['source'], labels=digest(path), live_holdout=live, points=points,
                cases=records, counts=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest='mode', required=True)
    train_args = mode.add_parser('train')
    train_args.add_argument('files', nargs=2, type=Path)
    eval_args = mode.add_parser('evaluate')
    eval_args.add_argument('frozen', type=Path)
    eval_args.add_argument('labels', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    if args.mode == 'train':
        result = train(args.files)
    else:
        frozen = json.loads(args.frozen.read_text())
        result = evaluate(frozen, args.labels, comparator=Path(frozen.get('comparator_path', CONTROL)))
        result['frozen'] = digest(args.frozen)
    with args.output.open('x') as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == '__main__':
    main()
