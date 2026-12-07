"""Freeze a pooled teacher-handoff student and compare it on the third capture."""
import argparse
from copy import copy
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from agent.direction_buffer import DirectionBuffer
from agent.replay_hrl import rebase
from scripts.correct_budget_ranker import PREVIOUS, load_student, trajectory_states, verified_directions
from scripts.train_budget_groups import make_row, short_set
from scripts.train_budget_ranker import FULL, GRID, REFERENCE, SEED, fit, rollout, teacher_data
from scripts.train_replay_hrl import BASE, TEST, TRAIN, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


BRANCHES = Path('runs/hrl-young-budget-branches-001/report.json')


def handoff_rows(fold, anchor):
    rows = []
    for branch in fold['branches']:
        if branch['action'] != branch['original']:
            continue
        for record in branch['labels']:
            view = copy(anchor)
            view.frame = record['frame']
            view.position = np.array(record['position'])
            sample = anchor.episode.samples[view.frame]
            view.scene = replace(sample.scene, player=tuple(view.position))
            view.belief = frozenset(DirectionBuffer(q['requested'], q['applied'], tuple(q['pending']))
                                    for q in record['belief'])
            obs = rebase(sample.observation, view.position)
            valid = short_set(view, obs)
            if valid != record['valid']:
                raise AssertionError('Archived handoff label changed')
            if valid:
                rows.append(make_row(view, obs, dict.fromkeys(valid, 1.)))
    if len(rows) != fold['variants']['original']['extra']:
        raise AssertionError('Handoff row count changed')
    return rows


def evaluate_capture(plan, sources, worker, models):
    test_hash = digest(TEST)
    if test_hash in sources.values():
        raise AssertionError('Test file matches a training source')
    episodes = load_capture(TEST, sources[str(BASE)])
    if not episodes:
        raise ValueError('Empty third capture')

    cases, skipped = [], []
    for index, episode in enumerate(episodes):
        for start in plan['starts']:
            if start not in episode.priors:
                if start == 0:
                    raise AssertionError('Missing episode start')
                skipped.append(dict(episode=episode.number, start=start, reason='no calibrated start'))
                continue
            anchor = CoverageEnv(episodes, worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=index, frame=start, delay=0))
            for delay in plan['delays']:
                case = dict(episode=episode.number, start=start, delay=delay, limit=episode.end,
                            position=anchor.position.tolist(), buffer=asdict(anchor.buffer), runs={})
                for name, ranker in models.items():
                    run = rollout(anchor, delay, ranker)
                    if any(d['checked'] > 20 or len(d['shortlist']) > 2 for d in run['decisions']):
                        raise AssertionError('Budget exceeded')
                    if run['outcome'] == 'no_verified_route':
                        for view, obs in trajectory_states(anchor, run):
                            pass
                        run['stop_short'] = short_set(view, obs)
                        run['stop_wide'] = sorted(verified_directions(view, obs))
                        if set(run['stop_short']).intersection(run['decisions'][-1]['shortlist']):
                            raise AssertionError('Terminal shortlist mismatch')
                    case['runs'][name] = run
                cases.append(case)
                print('Episode/start/delay', episode.number, start, delay,
                      [(k, v['end']) for k, v in case['runs'].items()], flush=True)
    return test_hash, cases, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    parent_path = PREVIOUS / 'report.json'
    parent = json.loads(parent_path.read_text())
    branches = json.loads(BRANCHES.read_text())
    sources, anchors, data, _ = teacher_data()
    sources.update({str(p): digest(p) for p in (REFERENCE, FULL, GRID)})
    if (sources != parent['sources'] or sources != branches['sources']
            or branches['parent_sha256'] != digest(parent_path) or set(data) != set(map(str, TRAIN))
            or str(TEST) in sources):
        raise AssertionError('Training provenance mismatch')
    pooled = parent['pooled']
    baseline = load_student(PREVIOUS, pooled['checkpoint'], pooled['sha256'], pooled['inputs'])
    extra = []
    counts = {}
    for fold in branches['folds']:
        source, = fold['train_sources']
        anchor, = [a for (s, _), a in anchors.items() if s == source]
        rows = handoff_rows(fold, anchor)
        counts[source] = len(rows)
        extra.extend(rows)
    demonstrations = [row for rows in data.values() for row in rows]
    if len(demonstrations) != pooled['train_rows'] or set(counts) != set(data):
        raise AssertionError('Pooled dataset mismatch')
    model, unique = fit(demonstrations + extra)
    candidate = out / 'student-handoff.pt'
    torch.save(model.state_dict(), candidate)
    candidate_hash = digest(candidate)
    model = load_student(out, candidate.name, candidate_hash, pooled['inputs'])
    plan = dict(seed=SEED, training_sources=sources, branch_report_sha256=digest(BRANCHES),
                baseline_sha256=pooled['sha256'], candidate_sha256=candidate_hash, demos=len(demonstrations),
                extra=counts, unique=unique, test=str(TEST), starts=[0, 340], delays=[0, 1], all_episodes=True)
    (out / 'frozen.json').write_text(json.dumps(plan, indent=2))
    test_hash, cases, skipped = evaluate_capture(plan, sources, anchor.worker, dict(baseline=baseline, handoff=model))
    if digest(TEST) != test_hash or digest(candidate) != candidate_hash:
        raise AssertionError('Frozen inputs changed during evaluation')
    (out / 'report.json').write_text(json.dumps(dict(frozen=plan, test_sha256=test_hash, cases=cases,
                                                     skipped=skipped), allow_nan=False, indent=2))


if __name__ == '__main__':
    main()

