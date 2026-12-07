"""Audit long-horizon top-two preferences on additional sequential-input captures."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from agent.replay_hrl import ReplayWorker
from scripts.audit_training_escape import fork_env
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_continuation import student_env
from scripts.train_replay_hrl import BASE, TEST, TRAIN, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


CAPTURES = [Path('runs/laser-planner-shadow.jsonl'), Path('runs/laser-planner-buffered-timing-shadow.jsonl')]
HORIZONS = (60, 240, 480)


def fingerprint(episode):
    h = hashlib.sha256()
    for frame in sorted(episode.samples):
        obs = episode.samples[frame].observation
        for key in sorted(obs):
            h.update(np.asarray(obs[key]).tobytes())
    return h.hexdigest()


def advance(env, start, cap):
    while env.frame - start < cap:
        _, _, done, _, info = env.step(0)
        if done:
            return dict(frames=env.frame - start, outcome=info['outcome'])
    return dict(frames=env.frame - start, outcome='cap')


def label(root):
    top = root.audit[-1]['shortlist']
    row = dict(source=root.episode.source, episode=root.episode.number, frame=root.frame, end=root.episode.end,
               position=root.position.tolist(), buffer=asdict(root.buffer), top=top, stages={})
    branches, results = {}, {}
    for action in top:
        choices, _ = small_search(root.scene, root.belief, [action], 2)
        if not choices:
            row['reason'] = 'shortlist_fails_short_search'
            return row
        for delay in (0, 1):
            env = fork_env(root)
            env.choices, env.fixed_delay = choices, delay
            branches[action, delay] = env
    if len(top) != 2:
        row['reason'] = 'single_proposal'
        return row
    remaining = root.episode.end - root.frame
    for cap in (*HORIZONS, remaining):
        # The last stage observes actual endpoints even for traces shorter than 480.
        for k, env in branches.items():
            if k not in results or results[k]['outcome'] == 'cap':
                results[k] = advance(env, root.frame, cap)
        values = [[results[a,d].copy() for d in (0,1)] for a in top]
        diffs = [a['frames']-b['frames'] for a,b in zip(*values)]
        row['stages'][str(cap)] = dict(values=values, diffs=diffs, winner=(
            top[0] if min(diffs)>=32 else top[1] if max(diffs)<=-32 else None))
        if cap == 60 and any(v['frames'] < 60 for vs in values for v in vs):
            row['reason'] = 'below_60'
            return row
    if any(v['outcome'] == 'cap' for v in results.values()):
        raise AssertionError('Unresolved endpoint')
    row['reason'] = 'extended'
    return row


def weight_endpoint_groups(rows):
    # Group identical action pairs and observed action-specific termination patterns within each episode.
    groups = Counter()
    for row in rows:
        if row['reason'] != 'extended':
            continue
        stage = row['stages'][str(row['end']-row['frame'])]
        if stage['winner'] is None:
            continue
        signature = (row['source'], row['episode'], tuple(sorted(
            (a, tuple((row['frame']+v['frames'],v['outcome']) for v in vs))
            for a,vs in zip(row['top'],stage['values']))))
        row['endpoint_group'] = repr(signature)
        groups[row['endpoint_group']] += 1
    for row in rows:
        if 'endpoint_group' in row:
            row['group_weight'] = 1/groups[row['endpoint_group']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    parent = json.loads((PREVIOUS/'report.json').read_text())['pooled']
    model = load_student(PREVIOUS, parent['checkpoint'], parent['sha256'], parent['inputs'])
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE, device='cpu')
    worker = ReplayWorker(backend.action_logits, prune_failed=True)
    model_hash = digest(BASE)
    seen = {fingerprint(ep) for p in TRAIN for ep in load_capture(p, model_hash)}
    rows, files, episodes_meta, skipped = [], {}, [], []
    for path in CAPTURES:
        if path in (*TRAIN, TEST):
            raise ValueError('Expected an additional capture')
        with path.open() as f:
            header = json.loads(next(f))
        if (header['task'] != 'stage06-young-demon-lord-character01-lunatic'
                or header['policy'] != 'laser_ppo_deterministic_held' or header.get('input_timing_contract') is not None):
            raise ValueError('Unexpected controller or input timing')
        files[str(path)] = digest(path)
        episodes = load_capture(path, model_hash, include_legacy_shadows=True)
        for i, ep in enumerate(episodes):
            identity = fingerprint(ep)
            if identity in seen:
                raise ValueError('Repeated capture trajectory')
            seen.add(identity)
            episodes_meta.append(dict(source=ep.source, episode=ep.number, end=ep.end, observation_hash=identity))
            for frame in range(96, ep.end-60, 96):
                if frame not in ep.priors or len(ep.priors[frame]) != 1:
                    skipped.append(dict(source=ep.source, episode=ep.number, frame=frame))
                    continue
                anchor = CoverageEnv(episodes, worker, verify=True)
                anchor.reset(seed=0, options=dict(episode=i, frame=frame, delay=0))
                root = student_env(anchor, 0, model)
                rows.append(label(root))
            print(ep.source,ep.number,ep.end,Counter(x['reason'] for x in rows),flush=True)
    weight_endpoint_groups(rows)
    with out.open('x') as f:
        json.dump(dict(files=files, base_sha256=model_hash, student_sha256=parent['sha256'], stride=96, margin=32,
                       episodes=episodes_meta, skipped=skipped, rows=rows),f,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()

