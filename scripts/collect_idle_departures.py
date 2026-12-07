"""Label verified departures from rest along frozen training trajectories."""
import argparse
import json
from pathlib import Path

import torch

from agent.short_planner import VECTORS
from scripts.audit_budget_capture_ties import fingerprint
from scripts.audit_budget_extended_ties import run_direction
from scripts.compare_verified_order import GeometryAudit, MOTION, load_models, restore, summarize
from scripts.train_budget_first_miss import SPLIT, load_worker
from scripts.train_budget_ranker import CoverageEnv, rollout
from scripts.train_replay_hrl import digest, load_capture


REFERENCE = Path('runs/hrl-young-movement-order-training-001.json')
FIELDS = ['idle_gap', 'gap_gain', 'idle_ttc', 'ttc_gain', 'move_x', 'move_y',
          'previous_idle', 'previous_alignment', 'applied_alignment', 'pending_fraction']


def features(geometry, move, belief):
    gap, ttc = geometry[0]
    other_gap, other_ttc = geometry[move]
    prev, = {q.requested for q in belief}
    heading = VECTORS[move]
    applied = sum(float(VECTORS[q.applied] @ heading) for q in belief) / len(belief)
    return [gap, other_gap - gap, ttc, other_ttc - ttc, *heading.tolist(), float(prev == 0),
            float(VECTORS[prev] @ heading), applied, sum(bool(q.pending) for q in belief) / len(belief)]


def selected_frames(decisions):
    eligible = [d for d in decisions if d.get('first') == 0 and d.get('proposed') != 0]
    if not eligible:
        return set()
    urgent = min(eligible, key=lambda d: d['geometry'][0][1])
    return {d['frame'] for d in (eligible[0], urgent, eligible[-1])}


def label_episode(ep, h, model, worker, prefixes, refs=None):
    rows, visited = [], []
    cache = {}
    for start, delay in prefixes:
        if start not in ep.priors:
            continue
        anchor = CoverageEnv([ep], worker, verify=True)
        anchor.reset(seed=0, options=dict(episode=0, frame=start, delay=delay))
        base = rollout(anchor, delay, model, env_class=GeometryAudit)
        summary = summarize(base)
        if refs is not None and summary != refs[ep.number, start, delay]:
            raise ValueError('Baseline differs')
        targets = selected_frames(base['decisions'])
        visited.append(dict(episode=ep.number, start=start, delay=delay, frames=sorted(targets)))
        if refs is None:
            visited[-1]['baseline'] = summary
        if not targets:
            continue
        env, _ = restore(anchor, duration=None)
        env.__class__ = GeometryAudit
        env.fixed_delay, env.model, env.audit = delay, model, []
        env._prepare()
        while True:
            if env.frame in targets:
                d = env.audit[-1]
                move = d['proposed']
                key = (env.frame, tuple(env.position), env.buffer, env.belief, env.previous_features.tobytes())
                if key not in cache:
                    trials = [[run_direction(env, a, branch_delay, ep.end - env.frame)
                               for branch_delay in (0, 1)] for a in (0, move)]
                    if any(t is None for arm in trials for t in arm):
                        raise ValueError('Verified branch failed')
                    delta = [b['frames'] - a['frames'] for a, b in zip(*trials)]
                    cache[key] = dict(source=ep.source, episode=ep.number, fingerprint=h, frame=env.frame, move=move,
                                      features=features(d['geometry'], move, env.belief), trials=trials,
                                      delta=delta, origins=[])
                    rows.append(cache[key])
                row = cache[key]
                original = row['trials'][0][delay]
                if (row['move'] != move or original['outcome'] != base['outcome']
                        or env.frame + original['frames'] != base['end']):
                    raise ValueError('Original branch differs')
                row['origins'].append([start, delay])
            if env.frame == max(targets):
                break
            if env.step(0)[2]:
                raise ValueError('Target outside trajectory')
    return rows, visited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_index', type=int, choices=(0, 1))
    parser.add_argument('--alternate-prefixes', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    models, hashes = load_models()
    worker = load_worker()
    ref = json.loads(REFERENCE.read_text())
    plan = json.loads((MOTION / 'frozen.json').read_text())
    source = sorted(ref['sources'])[args.source_index]
    if (ref['model'] != hashes['motion'] or digest(Path(source)) != ref['sources'][source]
            or digest(SPLIT) != plan['split']):
        raise ValueError('Training sources changed')
    split = json.loads(SPLIT.read_text())
    ids = {s['episode'] for s in split['splits'] if s['source'] == source and s['split'] == 'training'}
    refs = {(c['episode'], c['start'], c['delay']): c['baseline'] for c in ref['cases'] if c['source'] == source}
    model = models['motion']
    rows, visited = [], []
    for ep in load_capture(Path(source), plan['worker'], cached_shadow=True):
        if ep.number not in ids:
            continue
        h = fingerprint(ep)
        if h not in plan['train_hashes']:
            raise ValueError('Episode is outside training split')
        prefixes = [(0, int(args.alternate_prefixes)), (340, int(not args.alternate_prefixes))]
        sampled, traversed = label_episode(ep, h, model, worker, prefixes, refs)
        rows.extend(sampled)
        visited.extend(traversed)
        print(ep.number, len(rows), flush=True)
    with args.output.open('x') as stream:
        json.dump(dict(reference=digest(REFERENCE), model=hashes['motion'], fields=FIELDS,
                       source=source, rows=rows, visited=visited), stream, allow_nan=False)


if __name__ == '__main__':
    main()
