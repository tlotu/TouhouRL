"""Isolate the first effective rerank in episode two of the third capture."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from agent.replay_hrl import ReplayWorker, rebase
from scripts.audit_training_escape import fork_env
from scripts.correct_budget_ranker import PREVIOUS, load_student, verified_directions
from scripts.evaluate_budget_local_gate import LocalRanker, SOURCE
from scripts.train_budget_continuation import student_env
from scripts.train_budget_groups import short_set
from scripts.train_budget_ranker import StudentEnv
from scripts.train_replay_hrl import BASE, TEST, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


FIRST_SWAP = Path('runs/hrl-young-first-swap-001.json')
REFERENCE = Path('runs/hrl-young-budget-local-gate-001/report.json')


class ScheduledEnv(StudentEnv):
    def _plan_options(self, obs):
        self.model = self.gate if (self.at if self.frame == self.intervention_frame else self.later) else self.base
        return super()._plan_options(obs)


def intervene(root, at, later, base, gate):
    env = fork_env(root)
    env.__class__ = ScheduledEnv
    env.intervention_frame = root.frame
    env.at, env.later, env.base, env.gate = at, later, base, gate
    # Replan the already prepared root once, from its exact physical state.
    env.audit = []
    env.choices, _, _ = env._plan_options(rebase(env.episode.samples[env.frame].observation, env.position))
    while True:
        _, _, done, _, info = env.step(0)
        if done:
            break
    rows = env.audit
    if any(r['checked'] > 20 or set(r['shortlist']) != set(r.get('base_top', r['shortlist'])) for r in rows):
        raise AssertionError('Budget or shortlist changed')
    result = dict(end=env.frame, outcome=info['outcome'], history=info['history'],
                  decisions=rows, min_clearance_px=info['min_clearance_px'])
    if info['outcome'] == 'no_verified_route':
        obs = rebase(env.episode.samples[env.frame].observation, env.position)
        result['short_verified'] = short_set(env, obs)
        result['wide_verified'] = sorted(verified_directions(env, obs))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frame', type=int, choices=(320, 344), default=320)
    args = parser.parse_args()
    out, frame = args.output, args.frame
    if out.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    previous = json.loads(REFERENCE.read_text())
    config = previous['frozen']
    model_info = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    base = load_student(PREVIOUS, model_info['checkpoint'], config['baseline_sha256'], model_info['inputs'])
    continuation = load_student(SOURCE, 'student-continuation.pt', config['continuation_sha256'], model_info['inputs'])
    gate = LocalRanker(base, continuation, *config['gates'][config['challenger']])
    source = json.loads((SOURCE / 'frozen.json').read_text())
    if digest(TEST) != previous['test_sha256'] or digest(BASE) != source['training_sources'][str(BASE)]:
        raise AssertionError('Replay input changed')
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE, device='cpu')
    worker = ReplayWorker(backend.action_logits, prune_failed=True)
    episodes = load_capture(TEST, digest(BASE))
    index, = [i for i, ep in enumerate(episodes) if ep.number == 2]
    evidence = FIRST_SWAP if frame == 344 else REFERENCE
    prior_swap = json.loads(evidence.read_text()) if frame == 344 else None
    if prior_swap and prior_swap['reference_sha256'] != digest(REFERENCE):
        raise AssertionError('Swap reference changed')
    cases = []
    for delay in (0, 1):
        ref, = [c for c in previous['cases'] if (c['episode'], c['start'], c['delay']) == (2, 0, delay)]
        controls = dict(baseline=ref['runs']['baseline'], both=ref['runs']['local'])
        if prior_swap:
            prior, = [c for c in prior_swap['cases'] if c['delay'] == delay]
            controls = dict(baseline=prior['runs']['baseline'], both=prior['runs']['after320'])
        anchor = CoverageEnv(episodes, worker, verify=True)
        anchor.reset(seed=0, options=dict(episode=index, frame=0, delay=0))
        root = student_env(anchor, delay, base)
        while root.frame < frame:
            _, _, done, _, _ = root.step(0)
            if done:
                raise AssertionError('Root unreachable')
        if root.frame != frame:
            raise AssertionError('Unexpected root frame')
        for ref_run in controls.values():
            if root.history != [h for h in ref_run['history'] if h['frame'] < frame]:
                raise AssertionError('Control prefix changed')
        case = dict(delay=delay, position=root.position.tolist(), buffer=asdict(root.buffer),
                    belief=[asdict(q) for q in root.belief], runs={})
        for name, at, later in [('baseline',False,False), (f'only{frame}',True,False),
                                (f'after{frame}',False,True), ('both',True,True)]:
            result = intervene(root, at, later, base, gate)
            request = next(h['request'] for h in result['history'] if h['frame'] == frame)
            expected = next(h['request'] for h in controls['both' if at else 'baseline']['history'] if h['frame'] == frame)
            if request != expected:
                raise AssertionError('Root manipulation failed')
            if name in ('baseline','both'):
                old = controls[name]
                if (result['end'], result['history'], result['outcome']) != (old['end'], old['history'], old['outcome']):
                    raise AssertionError('Control trajectory differs')
            case['runs'][name] = result
            print(delay, name, request, result['end'], result['outcome'], flush=True)
        cases.append(case)
    with out.open('x') as stream:
        json.dump(dict(reference_sha256=digest(evidence), capture_sha256=digest(TEST),
                       episode=2, frame=frame, frozen=config, cases=cases), stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()

