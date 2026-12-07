"""Measure live shadow timing and compare three frozen students on the same fresh capture."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from scripts.audit_budget_capture_ties import fingerprint
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.summarize_budget_shadow import summarize
from scripts.train_budget_first_miss import load_worker
from scripts.train_budget_motion_delta import COLUMNS, CONTROL, TemporalStudentEnv
from scripts.train_budget_ranker import CoverageEnv, StudentEnv, rollout
from scripts.train_replay_hrl import BASE, TRAIN, digest, load_capture
from agent.replay_hrl import HOLD


MOTION = Path('runs/hrl-young-motion-delta-001')


def load_models():
    plan = json.loads((MOTION / 'frozen.json').read_text())
    static = json.loads((CONTROL / 'frozen.json').read_text())
    base = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    if (digest(CONTROL / 'frozen.json') != plan['control_plan'] or tuple(plan['delta_columns']) != COLUMNS
            or plan['parent'] != base['sha256'] or digest(BASE) != plan['worker']):
        raise ValueError('Frozen comparison inputs changed')
    hashes = dict(original=base['sha256'], static=static['checkpoint'], motion=plan['checkpoint'])
    models = dict(original=load_student(PREVIOUS, base['checkpoint'], hashes['original'], base['inputs']),
                  static=load_student(CONTROL, 'student.pt', hashes['static'], static['inputs']),
                  motion=load_student(MOTION, 'student.pt', hashes['motion'], plan['candidate_inputs']))
    return models, hashes


def paired(episode, start, delay, models, worker):
    anchor = CoverageEnv([episode], worker, verify=True)
    anchor.reset(seed=0, options=dict(episode=0, frame=start, delay=delay))
    result = dict(episode=episode.number, start=start, delay=delay)
    for name, model in models.items():
        env_class = TemporalStudentEnv if name == 'motion' else StudentEnv
        run = rollout(anchor, delay, model, env_class=env_class)
        if any(len(d['shortlist']) > 2 or d['checked'] > 20 for d in run['decisions']):
            raise ValueError('Search budget exceeded')
        result[name] = {k: run[k] for k in ('end', 'outcome', 'min_clearance_px')}
    return result


def verify_shadow(capture):
    outcomes, history = [], Counter()
    with capture.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['event'] == 'reset':
                previous_frame = None
            elif row['event'] == 'transition':
                detail = row['budget_shadow']
                frame = row['info']['elapsed_frames'] - row['info']['delta_frames']
                if row['action'] != row['committed_action']:
                    raise ValueError('Applied action differs from baseline commitment')
                if detail['status'] == 'measured':
                    continuous = previous_frame == frame - HOLD
                    if (detail['has_previous_decision'] != continuous or len(detail['shortlist']) > 2
                            or detail['checked'] > 20):
                        raise ValueError('Shadow history or search budget differs')
                    history['continuous' if continuous else 'zero_delta'] += 1
                    previous_frame = frame
                if detail['queue_event_after_step'] == 'lost':
                    previous_frame = None
            elif row['event'] == 'episode_end':
                outcomes.append(row['reason'])
    return dict(outcomes=outcomes, measured_history=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    torch.set_num_threads(1)
    models, hashes = load_models()
    with args.capture.open() as stream:
        header = json.loads(next(stream))
    if header.get('budget_comparison') != hashes:
        raise ValueError('Capture did not use the frozen motion shadow')
    timing = summarize(args.capture)
    live = verify_shadow(args.capture)
    episodes = load_capture(args.capture, digest(BASE), budget_student=hashes['motion'])
    plan = json.loads((MOTION / 'frozen.json').read_text())
    previous = json.loads((MOTION / 'evaluation.json').read_text())
    seen = set(plan['train_hashes']) | {r['episode_hash'] for r in previous['cases']}
    for path in TRAIN:
        seen.update(fingerprint(e) for e in load_capture(path, digest(BASE)))
    worker = load_worker()
    cases, skipped, fingerprints = [], [], []
    for ep in episodes:
        h = fingerprint(ep)
        if h in seen:
            raise ValueError('Capture repeats an earlier episode')
        seen.add(h)
        fingerprints.append(h)
        for start in plan['eval_starts']:
            if start not in ep.priors:
                skipped.append([ep.number, start])
                continue
            for delay in plan['eval_delays']:
                cases.append(paired(ep, start, delay, models, worker))
    if not cases:
        raise ValueError('No calibrated comparison cases')
    totals = {}
    for name in models:
        wins = [c[name]['outcome'] == 'trace_end' for c in cases]
        motion = [c['motion']['outcome'] == 'trace_end' for c in cases]
        totals[name] = dict(completed=sum(wins), frames=sum(c[name]['end'] - c['start'] for c in cases),
                            motion_gains=sum(b and not a for a,b in zip(wins,motion)),
                            motion_losses=sum(a and not b for a,b in zip(wins,motion)))
    with args.output.open('x') as stream:
        json.dump(dict(capture=digest(args.capture), checkpoints=hashes, episodes=fingerprints, timing=timing, live=live,
                       cases=cases, skipped=skipped, totals=totals), stream, indent=2, allow_nan=False)
    print(json.dumps(totals))


if __name__ == '__main__':
    main()
