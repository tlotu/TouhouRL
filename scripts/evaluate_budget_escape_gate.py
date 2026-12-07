"""Compare a sign-crossing escape margin gate against the frozen student's fallback."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agent.replay_hrl import ReplayWorker
from scripts.audit_budget_escape_margin import CAPTURES, margins, warning
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_budget_local_gate import summarize
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_ranker import StudentEnv, rollout
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, TRAIN, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


class EscapeGateEnv(StudentEnv):
    def _search_pair(self, top, details):
        tick = perf_counter()
        on, wave = warning(self.scene)
        slack = None
        if on is not None and len(top) == 2 and len(self.belief) == 1:
            queue, = self.belief
            slack = margins(self.scene, queue, on, wave, True, top)
        swapped = slack is not None and slack[0] < 0 <= slack[1]
        ordered = top[::-1] if swapped else top[:]
        gate_ms = (perf_counter() - tick) * 1000
        verified = set()
        choices, checked = small_search(self.scene, self.belief, ordered, 2, verified=verified)
        before = next((action for action in top if action in verified), None)
        chosen = choices[0].route.actions[0] if choices else None
        details.update(base_top=top[:], swapped=swapped, on=on, slack=slack, gate_ms=gate_ms,
                       queue_count=len(self.belief), verified=sorted(verified), before=before, chosen=chosen)
        top[:] = ordered
        return choices, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--additional-captures', action='store_true')
    args = parser.parse_args()
    out = args.output
    if out.exists():
        parser.error('Output already exists')
    torch.set_num_threads(1)
    archive = 'hrl-young-cross-zero-cache-001.json' if args.additional_captures else 'hrl-young-escape-margin-001.json'
    reference = json.loads((Path('runs')/archive).read_text())
    sources = reference['sources']
    parent = json.loads((PREVIOUS/'report.json').read_text())['pooled']
    if args.additional_captures and (reference['student'] != parent['sha256'] or reference['worker'] != digest(BASE)):
        raise ValueError('Archived model changed')
    model = load_student(PREVIOUS, parent['checkpoint'], parent['sha256'], parent['inputs'])
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE, device='cpu')
    worker = ReplayWorker(backend.action_logits, prune_failed=True)
    cases, skipped = [], []
    paths = map(Path, sources) if args.additional_captures else [*TRAIN, *CAPTURES]
    for path in paths:
        if digest(path) != sources[str(path)]:
            raise ValueError('Capture hash changed')
        episodes = load_capture(path, digest(BASE), include_legacy_shadows=path in CAPTURES,
                                cached_shadow=args.additional_captures)
        for i, episode in enumerate(episodes):
            for start in (0, 340):
                if start not in episode.priors:
                    skipped.append([episode.source, episode.number, start])
                    continue
                anchor = CoverageEnv(episodes, worker, verify=True)
                anchor.reset(seed=0, options=dict(episode=i, frame=start, delay=0))
                for delay in (0, 1):
                    runs = {}
                    for name in (('baseline','gate') if delay == 0 else ('gate','baseline')):
                        cls = StudentEnv if name == 'baseline' else EscapeGateEnv
                        runs[name] = rollout(anchor, delay, model, env_class=cls)
                    if not any(r['before'] != r['chosen'] for r in runs['gate']['decisions']):
                        if runs['baseline']['history'] != runs['gate']['history']:
                            raise AssertionError('Trajectory changed without an action change')
                    cases.append(dict(source=episode.source, episode=episode.number, start=start, delay=delay, runs=runs))
            print('Completed', episode.source, episode.number, flush=True)
    stats = {name:summarize(cases, name) for name in ('baseline','gate')}
    for name in stats:
        rows = [r for c in cases for r in c['runs'][name]['decisions']]
        stats[name].update(decisions=len(rows), ms_p95=float(np.percentile([r['ms'] for r in rows],95)))
        if name == 'gate':
            stats[name].update(scored=sum(r['slack'] is not None for r in rows),
                               changed=sum(r['before'] != r['chosen'] for r in rows))
    out.write_text(json.dumps(dict(sources=sources, student=parent['sha256'], worker=digest(BASE),
                                   skipped=skipped, stats=stats, cases=cases), allow_nan=False))
    print(stats)


if __name__ == '__main__':
    main()
