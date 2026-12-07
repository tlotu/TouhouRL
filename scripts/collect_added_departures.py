"""Collect all prespecified departure probes on an additional capture."""
import argparse
import json
from pathlib import Path

import torch

from scripts.collect_idle_departures import FIELDS, label_episode
from scripts.audit_budget_capture_ties import CAPTURES
from scripts.compare_verified_order import MOTION, fingerprint, load_models, load_worker
from scripts.train_replay_hrl import TRAIN, digest, load_capture


LIVE = Path('runs/laser-budget-motion-training-001.jsonl')
PREFIXES = [(start, delay) for start in (0, 340) for delay in (0, 1)]
LEGACY_PREFIXES = [(start, delay) for start in (0, 160, 340, 512) for delay in (0, 1)]


def protected_hashes():
    seen = set()
    for group in ('training', 'development', 'archive', 'fresh'):
        path = Path(f'runs/hrl-young-movement-order-{group}-001.json')
        seen.update(json.loads(path.read_text())['episodes'])
    return seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path, choices=[*TRAIN, LIVE, *CAPTURES])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    models, hashes = load_models()
    worker = load_worker()
    plan = json.loads((MOTION / 'frozen.json').read_text())
    kwargs = dict(budget_student=hashes['motion']) if args.capture == LIVE else {}
    prefixes = PREFIXES
    seen = protected_hashes()
    if args.capture in CAPTURES:
        kwargs = dict(include_legacy_shadows=True)
        prefixes = LEGACY_PREFIXES
        archive = json.loads(Path('runs/hrl-young-capture-ties-001.json').read_text())
        if digest(args.capture) != archive['files'][str(args.capture)]:
            raise ValueError('Legacy archive changed')
        for name in ('leaf', 'reuse', 'live'):
            data = json.loads(Path(f'runs/hrl-young-idle-added-{name}-001.json').read_text())
            seen.update(data['episodes'].values())
    episodes = load_capture(args.capture, plan['worker'], **kwargs)
    if len(episodes) != 3:
        raise ValueError('Expected three complete episodes')
    rows, visited, ids = [], [], {}
    for ep in episodes:
        h = fingerprint(ep)
        if h in seen:
            raise ValueError('Duplicate episode')
        seen.add(h)
        ids[ep.number] = h
        sampled, traversed = label_episode(ep, h, models['motion'], worker, prefixes)
        rows.extend(sampled)
        visited.extend(traversed)
        print(ep.number, len(traversed), len(sampled), flush=True)
    with args.output.open('x') as stream:
        json.dump(dict(source=str(args.capture), sha256=digest(args.capture), model=hashes['motion'],
                       fields=FIELDS, episodes=ids, prefixes=prefixes, visited=visited, rows=rows),
                  stream, allow_nan=False)


if __name__ == '__main__':
    main()
