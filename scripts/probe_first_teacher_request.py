"""Replace only the first divergent nomination, then resume the frozen student."""
import argparse
import json
from pathlib import Path

import torch

from agent.replay_hrl import ReplayWorker
from scripts.audit_shadow_divergence import first_divergence
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.train_budget_ranker import CoverageEnv, StudentEnv, rollout
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, digest, load_capture


def probe(anchor, case, model):
    divergence = first_divergence(case)
    if divergence['kind'] != 'missing_from_two':
        return divergence

    class OneCorrection(StudentEnv):
        def _search_pair(self, top, details):
            if self.frame == divergence['frame']:
                if top != divergence['shortlist']:
                    raise ValueError('Frozen student shortlist differs')
                top = [divergence['teacher'], top[0]]
                details['corrected_order'] = top
            return super()._search_pair(top, details)

    result = rollout(anchor, case['delay'], model, env_class=OneCorrection)
    index = divergence['prefix_decisions']
    expected = case['full']['history'][:index + 1]
    actual = result['history'][:index + 1]
    if (len(actual) != len(expected) or
            any(any(a[k] != b[k] for k in ('frame', 'start', 'request', 'end'))
                for a, b in zip(actual, expected))):
        raise ValueError('Corrected prefix differs from teacher')
    return dict(**divergence, original_end=case['student']['end'], corrected_end=result['end'],
                corrected_outcome=result['outcome'], teacher_end=case['full']['end'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    comparison = json.loads(args.comparison.read_text())
    parent = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    if comparison['capture_sha256'] != digest(args.capture) or comparison['student_sha256'] != parent['sha256']:
        parser.error('Comparison provenance differs')
    model = load_student(PREVIOUS, parent['checkpoint'], parent['sha256'], parent['inputs'])
    episodes = {ep.number: ep for ep in load_capture(args.capture, digest(BASE), budget_student=parent['sha256'])}
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE, device='cpu')
    worker = ReplayWorker(backend.action_logits, prune_failed=True)
    rows = []
    for case in comparison['rows']:
        anchor = CoverageEnv([episodes[case['episode']]], worker, verify=True)
        anchor.reset(seed=0, options=dict(episode=0, frame=case['start'], delay=case['delay']))
        rows.append(probe(anchor, case, model))
    with args.output.open('x') as stream:
        json.dump(dict(comparison_sha256=digest(args.comparison), rows=rows), stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
