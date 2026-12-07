"""Extend the frozen departure model with one example per new episode, move and endpoint tuple."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.collect_added_departures import CAPTURES, LEGACY_PREFIXES, protected_hashes
from scripts.expand_idle_departure_gate import ORIGINAL_ROWS, unique_rows, validate
from scripts.train_idle_departure_gate import fit
from scripts.train_replay_hrl import digest


PARENT = Path('runs/hrl-young-idle-added-gate-001.json')


def endpoint_groups(rows):
    groups = {}
    for row in sorted(rows, key=lambda r: (r['frame'], min(r['origins']), tuple(r['features']))):
        ends = tuple((row['frame'] + branch['frames'], branch['outcome'])
                     for arm in row['trials'] for branch in arm)
        key = (row['fingerprint'], row['move'], ends)
        groups.setdefault(key, []).append(row)
    return groups


def train(paths):
    parent = json.loads(PARENT.read_text())
    if digest(ORIGINAL_ROWS) != parent['original_rows']:
        raise ValueError('Base samples changed')
    old = json.loads(ORIGINAL_ROWS.read_text())['samples']
    for name, checksum in parent['sources'].items():
        if digest(Path(name)) != checksum:
            raise ValueError('Additional training labels changed')
        old.extend(unique_rows(json.loads(Path(name).read_text())['rows']))
    base = fit(old)
    if any(not np.allclose(base[k], parent['gate'][k]) for k in base):
        raise ValueError('Parent model did not reproduce')
    reserved = protected_hashes() | set(parent['folds'])
    reserved.update(json.loads(Path('runs/hrl-young-idle-added-live-001.json').read_text())['episodes'].values())
    new_ids, sources, rows = [], [], []
    for path in paths:
        data = json.loads(path.read_text())
        validate(data, parent['model'])
        ids = list(data['episodes'].values())
        if len(ids) != len(set(ids)) or reserved.intersection(ids):
            raise ValueError('Repeated or held-out episode')
        if data['prefixes'] != [list(p) for p in LEGACY_PREFIXES]:
            raise ValueError('Unexpected collection schedule')
        reserved.update(ids)
        new_ids.extend(ids)
        sources.append(Path(data['source']))
        rows.extend(unique_rows(data['rows']))
    if sorted(sources) != sorted(CAPTURES):
        raise ValueError('Unexpected training captures')
    groups = endpoint_groups(rows)
    reps = [members[0] for members in groups.values()]
    samples = old + reps
    return dict(control=digest(PARENT), comparator_path=str(PARENT), model=parent['model'],
                fields=parent['fields'], ridge=parent['ridge'], gain_cap=parent['gain_cap'],
                sources={str(p): digest(p) for p in paths}, original_count=len(old), added_points=len(rows),
                groups=[dict(fingerprint=ep, move=move, endpoints=endpoints, episode=m[0]['episode'],
                             source=m[0]['source'], frames=[r['frame'] for r in m], delta=m[0]['delta'])
                        for (ep, move, endpoints), m in groups.items()],
                gate=fit(samples), folds={h: fit([r for r in samples if r['fingerprint'] != h]) for h in new_ids})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path, nargs=2)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    result = train(args.labels)
    with args.output.open('x') as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == '__main__':
    main()
