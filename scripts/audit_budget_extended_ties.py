"""Extend capped continuation ties on the two training captures."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path

import torch

from agent.replay_hrl import ReplayWorker
from scripts.audit_training_escape import fork_env
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_continuation import HORIZON, student_env
from scripts.train_replay_hrl import BASE, TRAIN, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


ARCHIVE = Path('runs/hrl-young-budget-continuation-001')
STRIDE = 96
MARGIN = 32


def run_direction(root, action, delay, limit):
    env = fork_env(root)
    env.limit = min(root.frame + limit, root.episode.end)
    env.fixed_delay = delay
    env.choices, _ = small_search(env.scene, env.belief, [action], 2)
    if not env.choices:
        return None
    while True:
        _, _, done, _, result = env.step(0)
        if done:
            return dict(frames=env.frame-root.frame, outcome=result['outcome'])


def inspect(root, actions, kind, cache):
    state = (root.episode.source, root.episode.number, root.frame, tuple(root.position),
             root.buffer, root.belief)
    outcomes = {}
    for action in actions:
        for delay in (0,1):
            key = (state, action, delay)
            if key not in cache:
                cache[key] = run_direction(root, action, delay, root.episode.end - root.frame)
            if cache[key] is None or cache[key]['frames'] < HORIZON:
                raise AssertionError('Extended branch failed to reproduce capped survival')
        outcomes[action] = [cache[state, action, delay] for delay in (0,1)]
    pairs = []
    for a,b in combinations(actions, 2):
        diff = [x['frames']-y['frames'] for x,y in zip(outcomes[a],outcomes[b])]
        winner = a if min(diff) >= MARGIN else b if max(diff) <= -MARGIN else None
        pairs.append(dict(actions=[a,b], difference=diff, robust_winner=winner))
    return dict(kind=kind, source=root.episode.source, episode=root.episode.number, frame=root.frame,
                limit=root.episode.end, position=root.position.tolist(), buffer=asdict(root.buffer),
                belief=[asdict(q) for q in sorted(root.belief, key=lambda q:(q.requested,q.applied,q.pending))],
                top=root.audit[-1]['shortlist'], outcomes=outcomes, pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    training = json.loads((ARCHIVE/'training.json').read_text())
    plan = json.loads((ARCHIVE/'frozen.json').read_text())
    parent = json.loads((PREVIOUS/'report.json').read_text())
    sources = plan['training_sources']
    if any(digest(Path(p)) != h for p,h in sources.items()) or digest(PREVIOUS/'report.json') != plan['parent_sha256']:
        raise AssertionError('Archived training sources changed')
    base = load_student(PREVIOUS,parent['pooled']['checkpoint'],plan['baseline_sha256'],parent['pooled']['inputs'])
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE, device='cpu')
    worker = ReplayWorker(backend.action_logits, prune_failed=True)
    episodes = [ep for path in TRAIN for ep in load_capture(path, sources[str(BASE)])]
    targets = defaultdict(dict)
    for row in training['labels']:
        tied = sorted(int(k) for k, scores in row['trials'].items() if all(v['frames']==HORIZON for v in scores))
        if len(tied) >= 2:
            targets[row['source'],row['episode'],row['start'],row['prefix_delay']][row['frame']] = (row,tied)
    cache, records, screens = {}, [], []
    for i, ep in enumerate(episodes):
        for start in (0,340):
            for delay in (0,1):
                wanted = targets[ep.source,ep.number,start,delay]
                systematic = start == delay == 0
                if not systematic and not wanted:
                    continue
                anchor = CoverageEnv(episodes,worker,verify=True)
                anchor.reset(seed=0,options=dict(episode=i,frame=start,delay=0))
                env = student_env(anchor,delay,base)
                while True:
                    if env.frame in wanted:
                        row, actions = wanted.pop(env.frame)
                        if list(env.position) != row['position'] or json.loads(json.dumps(asdict(env.buffer))) != row['buffer']:
                            raise AssertionError('Archived root changed')
                        records.append(dict(start=start, prefix_delay=delay, **inspect(env,actions,'archived',cache)))
                    if systematic and env.frame > 0 and env.frame % STRIDE == 0 and ep.end-env.frame > HORIZON:
                        top = env.audit[-1]['shortlist']
                        small = {a:[run_direction(env,a,d,HORIZON) for d in (0,1)] for a in top}
                        screens.append(dict(source=ep.source, episode=ep.number, frame=env.frame, trials=small))
                        if len(top)==2 and all(v and v['frames']==HORIZON for bs in small.values() for v in bs):
                            records.append(dict(start=start, prefix_delay=delay, **inspect(env,top,'systematic',cache)))
                    if not systematic and not wanted:
                        break
                    _, _, done, _, _ = env.step(0)
                    if done:
                        break
                if wanted:
                    raise AssertionError('Missed archived root')
        print(ep.source,ep.number,len(records),len(cache),flush=True)
    with out.open('x') as stream:
        json.dump(dict(model_sha256=plan['baseline_sha256'], archive_sha256=digest(ARCHIVE/'training.json'),
                       sources=sources, horizon=HORIZON, stride=STRIDE, margin=MARGIN, screens=screens,
                       records=records, unique_trials=len(cache)),stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()

