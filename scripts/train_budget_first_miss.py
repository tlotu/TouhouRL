"""Distill teacher switches, first missing proposals and four student handoff steps."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agent.boundary_control import feasible_actions
from agent.budget_ranker import direction_features
from agent.replay_hrl import HOLD, ReplayWorker, rebase
from agent.swept_collision import UniqueSweeps
from scripts.audit_budget_capture_ties import fingerprint
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_replay_budget import MANAGERS, small_search
from scripts.evaluate_replay_reselection import drive
from scripts.train_budget_ranker import CoverageEnv, mask
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, digest, load_capture


SPLIT = Path('runs/hrl-young-stop-rescues-cache-001.json')
GROUPS = ('first_miss', 'handoff', 'switch', 'hold')


def inputs(env, obs):
    return direction_features(env.scene, obs, env.belief, env.worker.logits(obs)), mask(feasible_actions(obs, HOLD))


def ranking(model, features, legal):
    with torch.inference_mode():
        scores = model(torch.from_numpy(features)).numpy()
    return sorted(np.flatnonzero(legal).tolist(), key=lambda a: (-scores[a], a))[:2]


class HandoffCollector(CoverageEnv):
    def step(self, slot):
        if not self.choices:
            return super().step(slot)
        obs = rebase(self.episode.samples[self.frame].observation, self.position)
        features, legal = inputs(self, obs)
        top = ranking(self.student, features, legal)
        teacher = self.choices[slot].route.actions[0]
        if not legal[teacher]:
            raise ValueError('Illegal teacher proposal')
        requested, = {q.requested for q in self.belief}
        if self.remaining is not None:
            group = 'handoff'
            self.remaining -= 1
        elif teacher not in top:
            group = 'first_miss'
            self.remaining = 4
        else:
            group = 'switch' if requested != teacher else 'hold'
        proposed = [teacher, top[0]] if group == 'first_miss' else top
        self.choices, _ = small_search(self.scene, self.belief, proposed, 2)
        chosen = self.choices[0].route.actions[0] if self.choices else None
        if group == 'first_miss' and chosen != teacher:
            raise ValueError('Correction failed verification')
        self.records.append(dict(frame=self.frame, group=group, teacher=teacher, previous=requested,
                                 chosen=chosen, top=top, features=features.tolist(), legal=legal.tolist()))
        if self.remaining == 0:
            self.limit = min(self.limit, self.frame + HOLD)
        return super().step(0)


def top_two_penalty(scores, legal, targets, weights, margin):
    others = legal.clone()
    others.scatter_(1, targets[:, None], False)
    second = scores.masked_fill(~others, -torch.inf).topk(2, dim=1).values[:, 1]
    chosen = scores.gather(1, targets[:, None]).squeeze(1)
    return (F.relu(second + margin - chosen) * weights).sum() / weights.sum()


def train(base, rows, order_pairs=None, *, weight_inputs=None, top_two=None, order_weights=None):
    x = torch.tensor([r['features'] for r in rows])
    legal = torch.tensor([r['legal'] for r in rows])
    targets = torch.tensor([r.get('training_target', r['teacher']) for r in rows])
    imitate = torch.tensor([r.get('imitate', True) for r in rows])
    keys = [(r['group'], v[:, :weight_inputs].numpy().tobytes()) for r, v in zip(rows, x)]
    counts = Counter(keys)
    distinct = Counter(group for group, _ in counts)
    weights = torch.tensor([1 / (distinct[group] * counts[group, key]) for group, key in keys])
    with torch.no_grad():
        prior = base(x).masked_fill(~legal, -1e4).softmax(-1)
    model = deepcopy(base)
    opt = torch.optim.AdamW(model.parameters(), lr=.0004)
    for _ in range(60):
        logp = model(x).masked_fill(~legal, -1e4).log_softmax(-1)
        imitation = F.nll_loss(logp, targets, reduction='none')
        retention = -(prior * logp).sum(-1)
        loss = ((imitation * imitate + .5 * retention) * weights).sum() / weights.sum()
        if order_pairs is not None:
            features, winner, other = order_pairs
            scores = model(features)
            idx = torch.arange(len(winner))
            penalties = F.softplus(scores[idx, other] - scores[idx, winner])
            order_loss = (penalties if order_weights is None else penalties * order_weights).mean()
            loss = loss + order_loss / len(distinct)
        if top_two is not None:
            features, legal_moves, actions, sample_weights, margin = top_two
            loss = loss + top_two_penalty(model(features), legal_moves, actions, sample_weights, margin)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(), distinct


def load_worker():
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE, device='cpu')
    return ReplayWorker(backend.action_logits, prune_failed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    split = json.loads(SPLIT.read_text())
    parent = json.loads((PREVIOUS / 'report.json').read_text())
    pooled = parent['pooled']
    if (digest(BASE) != split['worker'] or pooled['sha256'] != split['student']
            or digest(MANAGERS['paired']) != parent['sources'][str(MANAGERS['paired'])]):
        raise ValueError('Frozen reference changed')
    base = load_student(PREVIOUS, pooled['checkpoint'], pooled['sha256'], pooled['inputs'])
    worker = load_worker()
    projected = ReplayWorker(lambda obs: np.zeros(9), prune_failed=True, collision_factory=UniqueSweeps)
    manager = PPO.load(MANAGERS['paired'], device='cpu')
    rows, hashes = [], []
    for source, checksum in split['sources'].items():
        if digest(Path(source)) != checksum:
            raise ValueError('Training capture changed')
        ids = {r['episode'] for r in split['splits'] if r['source'] == source and r['split'] == 'training'}
        episodes = load_capture(Path(source), split['worker'], cached_shadow=True)
        for ep in episodes:
            if ep.number not in ids:
                continue
            hashes.append(fingerprint(ep))
            for start in (0, 340):
                if start not in ep.priors:
                    continue
                env = HandoffCollector([ep], worker, verify=True, attack_reward=True)
                env.remaining, env.records, env.student = None, [], base
                obs, _ = env.reset(seed=0, options=dict(episode=0, frame=start, delay=0))
                drive(env, obs, manager, projected, stop_at_horizon=True, prune_forecast_branches=True)
                rows.extend(dict(source=source, episode=ep.number, start=start, **r) for r in env.records)
                print(ep.number, start, Counter(r['group'] for r in env.records), flush=True)
    if len(set(hashes)) != len(hashes) or set(r['group'] for r in rows) != set(GROUPS):
        raise ValueError('Repeated training episode or empty group')
    archive = out / 'labels.json'
    archive.write_text(json.dumps(rows, allow_nan=False))
    model, distinct = train(base, rows)
    checkpoint = out / 'student.pt'
    torch.save(model.state_dict(), checkpoint)
    plan = dict(checkpoint=digest(checkpoint), parent=pooled['sha256'], inputs=pooled['inputs'],
                train_hashes=hashes, split=digest(SPLIT), labels=digest(archive), worker=digest(BASE),
                manager=digest(MANAGERS['paired']), counts=Counter(r['group'] for r in rows),
                distinct=distinct, steps=60, lr=.0004, retention_weight=.5, train_delay=0,
                eval_starts=[0, 340], eval_delays=[0, 1])
    (out / 'frozen.json').write_text(json.dumps(plan, indent=2))


if __name__ == '__main__':
    main()
