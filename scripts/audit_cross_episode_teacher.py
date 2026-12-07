"""Evaluate fixed teacher prefixes on the other five legacy training episodes."""
import argparse
import json
from pathlib import Path

import torch

from scripts.audit_departure_handoffs import FROZEN
from scripts.audit_departure_stop_recovery import RankedDeparture, stop_state
from scripts.audit_pre_stop_teacher import CONTROL_FRAMES, HORIZON, WIDTH, inspect_teacher, student_finish
from scripts.audit_training_escape import fork_env
from scripts.compare_verified_order import CoverageEnv, MOTION, fingerprint, load_capture, load_models, load_worker, restore
from scripts.expand_idle_departure_gate import validate
from scripts.train_replay_hrl import digest


STARTS = (0, 340)
LEAD = 32


class FeatureAudit(RankedDeparture):
    def _rank_scored(self, scores, features, allowed):
        self.student_input = features
        return super()._rank_scored(scores, features, allowed)


def describe(env):
    return dict(features=env.student_input.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=('planner', 'timing'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    label_path = Path(f'runs/hrl-young-idle-legacy-{args.source}-001.json')
    archive_path = Path(f'runs/hrl-young-idle-legacy-review-{args.source}-001.json')
    labels, archive, frozen = [json.loads(p.read_text()) for p in (label_path, archive_path, FROZEN)]
    models, hashes = load_models()
    validate(labels, hashes['motion'])
    if (frozen['sources'][str(label_path)] != digest(label_path) or archive['labels'] != digest(label_path)
            or archive['frozen'] != digest(FROZEN) or frozen['model'] != hashes['motion']):
        raise ValueError('Frozen training reference changed')
    worker = load_worker()
    plan = json.loads((MOTION / 'frozen.json').read_text())
    cases, roots, indices = [], [], {}
    for ep in load_capture(Path(labels['source']), plan['worker'], include_legacy_shadows=True):
        if args.source == 'timing' and ep.number == 3:
            continue
        h = fingerprint(ep)
        if labels['episodes'][str(ep.number)] != h:
            raise ValueError('Episode changed')
        for start in STARTS:
            for delay in (0, 1):
                row = dict(episode=ep.number, start=start, delay=delay, trace_end=ep.end)
                cases.append(row)
                if start not in ep.priors:
                    row['status'] = 'uncalibrated'
                    continue
                case, = (c for c in archive['cases'] if (c['episode'], c['start'], c['delay'])
                         == (ep.number, start, delay))
                anchor = CoverageEnv([ep], worker, verify=True)
                anchor.reset(seed=0, options=dict(episode=0, frame=start, delay=delay))
                env, _ = restore(anchor, duration=None)
                env.__class__ = FeatureAudit
                env.fixed_delay, env.model, env.audit, env.gate = delay, models['motion'], [], frozen['folds'][h]
                env._prepare()
                baseline = student_finish(env)
                if any(baseline[k] != case['expanded'][k] for k in ('end','outcome')):
                    raise ValueError('Student-only baseline differs')
                row['baseline'] = baseline
                if baseline['outcome'] != 'no_verified_route' or baseline['end'] - start < LEAD:
                    row['status'] = baseline['outcome'] if baseline['outcome'] != 'no_verified_route' else 'short_prefix'
                    continue
                target = baseline['end'] - LEAD
                while env.frame < target:
                    if env.step(0)[2]:
                        raise ValueError('Prefix stopped before intervention')
                if env.frame != target or not env.choices:
                    raise ValueError('Invalid pre-stop state')
                physical = dict(fingerprint=h, frame=target, position=env.position.tolist(),
                                original=env.choices[0].route.actions[0], **stop_state(env))
                key = json.dumps(physical, sort_keys=True)
                if key not in indices:
                    runs = []
                    for branch_delay in (0, 1):
                        branch = fork_env(env)
                        branch.fixed_delay = branch_delay
                        runs.append(inspect_teacher(branch, baseline if branch_delay == delay else None,
                                                    describe_state=describe))
                    indices[key] = len(roots)
                    roots.append(dict(episode=ep.number, trace_end=ep.end, state=physical, runs=runs))
                idx = indices[key]
                if roots[idx]['runs'][delay]['baseline'] != baseline:
                    raise ValueError('Merged root has a different continuation')
                row.update(status='probed', root=idx)
            print(ep.number, start, len(roots), flush=True)
    with args.output.open('x') as stream:
        json.dump(dict(source=labels['source'], frozen=digest(FROZEN), archive=digest(archive_path),
                       starts=STARTS, lead=LEAD, fixed_handoffs=[32,64], width=WIDTH, horizon=HORIZON,
                       max_teacher=CONTROL_FRAMES, cases=cases, roots=roots), stream, allow_nan=False)


if __name__ == '__main__':
    main()
