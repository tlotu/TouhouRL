"""Compare the executed student request and missing teacher request from identical roots."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from agent.replay_hrl import rebase
from scripts.audit_budget_extended_ties import MARGIN, run_direction
from scripts.audit_budget_capture_ties import fingerprint
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.train_budget_continuation import student_env
from scripts.train_budget_first_miss import SPLIT, inputs, load_worker
from scripts.train_budget_ranker import CoverageEnv
from scripts.train_replay_hrl import BASE, digest, load_capture


ARCHIVE = Path('runs/hrl-young-first-miss-student-001')


def preference(deltas):
    if min(deltas) >= 0 and max(deltas) >= MARGIN:
        return 'teacher'
    if max(deltas) <= 0 and min(deltas) <= -MARGIN:
        return 'student'
    if min(deltas) < 0 < max(deltas):
        return 'mixed'
    return 'tie' if deltas == [0, 0] else 'small'


def inspect(anchor, row, base, reference):
    prefix_delay = reference['delay']
    env = student_env(anchor, prefix_delay, base)
    while env.frame < row['frame']:
        if env.step(0)[2]:
            raise ValueError('Student stopped before the archived first miss')
    obs = rebase(env.episode.samples[env.frame].observation, env.position)
    features, legal = inputs(env, obs)
    teacher = row['teacher']
    shortlist = env.audit[-1]['shortlist']
    if (env.frame != row['frame'] or shortlist != row['top'] or teacher in shortlist
            or not np.array_equal(features, row['features']) or legal.tolist() != row['legal']
            or {q.requested for q in env.belief} != {row['previous']}):
        raise ValueError('Archived root differs')
    student = env.choices[0].route.actions[0] if env.choices else None
    trials = {}
    for name, action in [('student', student), ('teacher', teacher)]:
        trials[name] = []
        for delay in (0, 1):
            result = (dict(frames=0, outcome='no_verified_route') if action is None else
                      run_direction(env, action, delay, env.episode.end - env.frame))
            if result is None:
                raise ValueError('Forced action failed verification')
            trials[name].append(result)
    original = trials['student'][prefix_delay]
    if (env.frame + original['frames'], original['outcome']) != (reference['end'], reference['outcome']):
        raise ValueError('Baseline continuation differs')
    delta = [t['frames'] - s['frames'] for s, t in zip(trials['student'], trials['teacher'])]
    return dict(source=row['source'], episode=row['episode'], start=row['start'], frame=env.frame,
                limit=env.episode.end, position=env.position.tolist(), buffer=asdict(env.buffer),
                belief=[asdict(q) for q in sorted(env.belief, key=lambda q: (q.requested, q.applied, q.pending))],
                previous=row['previous'], shortlist=shortlist, student=student, teacher=teacher,
                trials=trials, delta=delta, preference=preference(delta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output already exists')
    torch.set_num_threads(1)
    frozen = json.loads((ARCHIVE / 'frozen.json').read_text())
    labels = ARCHIVE / 'labels.json'
    if digest(labels) != frozen['labels'] or digest(SPLIT) != frozen['split'] or digest(BASE) != frozen['worker']:
        raise ValueError('Frozen sources changed')
    split = json.loads(SPLIT.read_text())
    refs = {(r['source'], r['episode'], r['start']): r for r in split['runs']
            if r['split'] == 'training' and r['delay'] == frozen['train_delay']}
    targets = [r for r in json.loads(labels.read_text()) if r['group'] == 'first_miss']
    parent = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    base = load_student(PREVIOUS, parent['checkpoint'], frozen['parent'], frozen['inputs'])
    worker = load_worker()
    rows = []
    for source, checksum in split['sources'].items():
        path = Path(source)
        if digest(path) != checksum:
            raise ValueError('Training capture changed')
        episodes = {e.number: e for e in load_capture(path, frozen['worker'], cached_shadow=True)}
        for row in targets:
            if row['source'] != source:
                continue
            ep = episodes[row['episode']]
            key = (source, ep.number, row['start'])
            if key not in refs or fingerprint(ep) not in frozen['train_hashes']:
                raise ValueError('Non-training root')
            anchor = CoverageEnv([ep], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=row['start'], delay=frozen['train_delay']))
            result = inspect(anchor, row, base, refs[key])
            print(path.stem, ep.number, row['start'], result['delta'], flush=True)
            rows.append(result)
    if len(rows) != len(targets) or len(rows) != frozen['counts']['first_miss']:
        raise ValueError('Missing root')
    with out.open('x') as stream:
        json.dump(dict(labels=frozen['labels'], student=frozen['parent'], split=frozen['split'],
                       prefix_delay=frozen['train_delay'], margin=MARGIN, rows=rows,
                       counts=Counter(r['preference'] for r in rows)), stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
