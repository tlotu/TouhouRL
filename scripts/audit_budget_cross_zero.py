"""Label distinct student states with verified moves on opposite sides of zero slack."""
import argparse
from collections import Counter
from dataclasses import astuple
import json
from pathlib import Path

import torch

from agent.replay_hrl import HOLD, ReplayWorker
from scripts.audit_budget_capture_ties import fingerprint
from scripts.audit_budget_escape_margin import CAPTURES, EXAMPLES, margins, warning
from scripts.audit_budget_extended_ties import MARGIN, run_direction
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_ranker import StudentEnv
from scripts.train_budget_continuation import student_env
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, TRAIN, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


class VerifiedStudent(StudentEnv):
    def _search_pair(self, top, details):
        verified = set()
        result = small_search(self.scene, self.belief, top, 2, verified=verified)
        details['verified'] = sorted(verified)
        return result


def scan(env, stop, seen, rows, counts):
    while env.frame < stop:
        counts['visits'] += 1
        key = (env.frame, tuple(env.position), env.buffer, env.belief)
        if key not in seen:
            seen.add(key)
            counts['distinct'] += 1
            row = env.audit[-1]
            on, wave = warning(env.scene)
            if on is not None and on > 2 * HOLD and len(env.belief) == 1:
                counts['far_warning_unique_queue'] += 1
                if len(row['verified']) == 2:
                    counts['both_verified'] += 1
                    top = row['shortlist']
                    slack = margins(env.scene, env.buffer, on, wave, True, top)
                    if min(slack) < 0 <= max(slack):
                        trials = [[run_direction(env, a, delay, env.episode.end-env.frame)
                                   for delay in (0, 1)] for a in top]
                        if any(t is None for pair in trials for t in pair):
                            raise AssertionError('Forced move failed verification')
                        gain = [x['frames']-y['frames'] for x,y in zip(*trials)]
                        winner = 0 if min(gain) >= MARGIN else 1 if max(gain) <= -MARGIN else None
                        rows.append(dict(source=env.episode.source, episode=env.episode.number,
                                         frame=env.frame, start=env.start, path_delay=env.fixed_delay,
                                         position=env.position.tolist(), queue=astuple(env.buffer),
                                         on=on, top=top, slack=slack, trials=trials, gain_first=gain,
                                         winner_index=winner))
        if env.step(0)[2]:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--additional-captures', action='store_true')
    args = parser.parse_args()
    out = args.output
    if out.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    ref = json.loads(Path('runs/hrl-young-escape-gate-001.json').read_text())
    exclude = {(c['source'],c['episode']) for c in json.loads(EXAMPLES.read_text())['cases']}
    parent = json.loads((PREVIOUS/'report.json').read_text())['pooled']
    model = load_student(PREVIOUS, parent['checkpoint'], ref['student'], parent['inputs'])
    if digest(BASE) != ref['worker']:
        raise ValueError('Worker changed')
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE, device='cpu')
    worker = ReplayWorker(backend.action_logits, prune_failed=True)
    rows, coverage = [], []
    paths = [*TRAIN, *CAPTURES]
    hashes = ref['sources']
    known = set()
    if args.additional_captures:
        known = {fingerprint(ep) for path in paths for ep in
                 load_capture(path, ref['worker'], include_legacy_shadows=path in CAPTURES)}
        paths = [Path('runs/laser-planner-cache-shadow.jsonl'), Path('runs/laser-planner-switch-guard-shadow.jsonl')]
        hashes = {str(p):digest(p) for p in paths}
    for path in paths:
        if digest(path) != hashes[str(path)]:
            raise ValueError('Capture changed')
        episodes = load_capture(path, ref['worker'], include_legacy_shadows=path in CAPTURES,
                                cached_shadow=args.additional_captures)
        for i, ep in enumerate(episodes):
            if (ep.source, ep.number) in exclude:
                continue
            identity = fingerprint(ep)
            if identity in known:
                raise ValueError('Duplicate episode')
            known.add(identity)
            seen, counts = set(), Counter()
            for start in sorted({0,340,*range(96,ep.end,96)}):
                if start not in ep.priors:
                    counts['skipped_starts'] += 1
                    continue
                anchor = CoverageEnv(episodes,worker,verify=True)
                anchor.reset(seed=0,options=dict(episode=i,frame=start,delay=0))
                for delay in (0,1):
                    env = student_env(anchor,delay,model)
                    env.__class__ = VerifiedStudent
                    env._prepare()
                    scan(env, ep.end if start in (0,340) else min(start+96,ep.end), seen, rows, counts)
            coverage.append(dict(source=ep.source,episode=ep.number,counts=counts,observation_sha256=identity))
            print(ep.source,ep.number,counts,'labels so far',len(rows),flush=True)
    with out.open('x') as stream:
        json.dump(dict(sources=hashes,student=ref['student'],worker=ref['worker'],
                       excluded=sorted(exclude),coverage=coverage,rows=rows),stream,allow_nan=False)


if __name__ == '__main__':
    main()
