"""Probe a down/down-right preference reversal and repeat the comparison on other training episodes."""
import argparse
from collections import Counter
from copy import copy, deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agent.replay_hrl import rebase
from scripts.audit_budget_capture_ties import fingerprint
from scripts.audit_budget_extended_ties import run_direction
from scripts.audit_filtered_losses import chosen
from scripts.audit_first_miss_returns import preference
from scripts.collect_budget_order_pairs import FILTERED
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_continuation import student_env
from scripts.train_budget_first_miss import SPLIT, inputs, load_worker, ranking
from scripts.train_budget_ranker import CoverageEnv
from scripts.train_replay_hrl import BASE, digest, load_capture


ORDER = Path('runs/hrl-young-success-order-student-001')
PAIRS = Path('runs/hrl-young-success-order-pairs-001.json')
DOWN, DIAGONAL = 5, 4
FIELDS = dict(direction=[0, 1], actor=[2], queue=list(range(3, 8)),
              boundary=[8, 13, 18, 23], boss=[9, 14, 19, 24], bullets=[10, 15, 20, 25],
              active_lasers=[11, 16, 21, 26], warning_lasers=[12, 17, 22, 27])


def margin(model, x):
    with torch.inference_mode():
        scores = model(x)
    return (scores[..., DOWN] - scores[..., DIAGONAL]).tolist()


def diagnose(archived, models):
    rows = sorted((r for r in archived if Path(r['source']).name == 'laser-planner-switch-guard-shadow.jsonl'
                   and (r['episode'], r['start'], r['delay']) == (8, 340, 1) and r['frame'] in (348, 352)),
                  key=lambda r: r['frame'])
    if [r['winner'] for r in rows] != [DOWN, DIAGONAL]:
        raise ValueError('Reference pair changed')
    x = torch.tensor([r['features'] for r in rows])
    if x.shape != (2, 9, 28):
        raise ValueError('Unexpected feature schema')
    probe = deepcopy(models['ordered'])
    optimizer = torch.optim.Adam(probe.parameters(), lr=.001)
    for _ in range(100):
        scores = probe(x)
        diff = scores[:, DOWN] - scores[:, DIAGONAL]
        loss = F.softplus(torch.stack((-diff[0], diff[1]))).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    models['two_state_probe'] = probe.eval()
    margins = {name: margin(m, x) for name, m in models.items()}
    changes = {}
    for name, cols in FIELDS.items():
        swap = x[0].clone()
        swap[:, cols] = x[1][:, cols]
        changes[name] = dict(max_abs_change=float((x[1][:, cols] - x[0][:, cols]).abs().max()),
                             swapped_margin=margin(models['ordered'], swap))
    return dict(margins=margins, changed_values=int((x[1] != x[0]).sum()), fields=changes,
                examples=[{k: r[k] for k in ('frame', 'position', 'buffer', 'delta_base_minus_filtered')}
                          for r in rows])


def eligible(env, legal):
    if not (legal[DOWN] and legal[DIAGONAL]):
        return False
    verified = set()
    small_search(env.scene, env.belief, [DOWN, DIAGONAL], 2, verified=verified)
    return verified == {DOWN, DIAGONAL}


def measure(env, x, models, cache):
    key = (env.episode.source, env.episode.number, env.frame, tuple(env.position), env.buffer, env.belief)
    if key not in cache:
        root = copy(env)
        root.model = models['filtered']
        trials = [[run_direction(root, a, d, env.episode.end - env.frame) for d in (0, 1)]
                  for a in (DOWN, DIAGONAL)]
        if any(t is None for arm in trials for t in arm):
            raise ValueError('Verified pair failed')
        delta = [a['frames'] - b['frames'] for a, b in zip(*trials)]
        label = preference(delta)
        cache[key] = dict(source=env.episode.source, episode=env.episode.number, frame=env.frame,
                          position=env.position.tolist(), features=x.tolist(), trials=trials, delta=delta,
                          winner={'teacher': DOWN, 'student': DIAGONAL}.get(label),
                          margins={name: margin(m, torch.from_numpy(x)) for name, m in models.items()})
    return cache[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    plan = json.loads((ORDER / 'frozen.json').read_text())
    split = json.loads(SPLIT.read_text())
    if digest(PAIRS) != plan['pairs_sha256'] or digest(SPLIT) != plan['split'] or digest(BASE) != plan['worker']:
        raise ValueError('Frozen sources differ')
    previous = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    models = dict(base=load_student(PREVIOUS, previous['checkpoint'], plan['parent'], plan['inputs']),
                  filtered=load_student(FILTERED, 'student.pt', plan['filtered'], plan['inputs']),
                  ordered=load_student(ORDER, 'student.pt', plan['checkpoint'], plan['inputs']))
    archived = json.loads(PAIRS.read_text())['rows']
    diagnosis = diagnose(archived, models)
    labels = ORDER / 'labels.json'
    if digest(labels) != plan['labels']:
        raise ValueError('First-miss labels differ')
    teacher = [r for r in json.loads(labels.read_text()) if r.get('preference') == 'teacher']
    retention = {}
    for name, model in models.items():
        top = [ranking(model, np.array(r['features'], dtype=np.float32), r['legal']) for r in teacher]
        retention[name] = dict(n=len(top), first=sum(t[0] == r['training_target'] for t,r in zip(top,teacher)),
                               two=sum(r['training_target'] in t for t,r in zip(top,teacher)))
    excluded = {(r['source'], r['episode']) for r in archived}
    worker = load_worker()
    cases, cache = [], {}
    for source, checksum in split['sources'].items():
        if digest(Path(source)) != checksum:
            raise ValueError('Training capture changed')
        wanted = {r['episode'] for r in split['splits'] if r['source'] == source and r['split'] == 'training'
                  and (source, r['episode']) not in excluded}
        for ep in load_capture(Path(source), plan['worker'], cached_shadow=True):
            if ep.number not in wanted:
                continue
            if fingerprint(ep) not in plan['train_hashes']:
                raise ValueError('Unexpected training episode')
            for start in (0, 340):
                case = dict(source=source, episode=ep.number, start=start, rows=[])
                cases.append(case)
                if start not in ep.priors:
                    case['skip'] = 'uncalibrated_start'
                    continue
                anchor = CoverageEnv([ep], worker, verify=True)
                anchor.reset(seed=0, options=dict(episode=0, frame=start, delay=0))
                env = student_env(anchor, 0, models['base'])
                while True:
                    followup = bool(case['rows'])
                    if followup or chosen(env) in (DOWN, DIAGONAL):
                        x, legal = inputs(env, rebase(ep.samples[env.frame].observation, env.position))
                        if eligible(env, legal):
                            measured = measure(env, x, models, cache)
                            case['rows'].append(measured)
                    if followup or env.step(0)[2]:
                        break
                print(Path(source).stem, ep.number, start, [r['frame'] for r in case['rows']], flush=True)
    summary = {}
    clear = [r for r in cache.values() if r['winner'] is not None]
    for name in models:
        summary[name] = sum((r['margins'][name] > 0 if r['winner'] == DOWN else r['margins'][name] < 0)
                            for r in clear)
    with out.open('x') as stream:
        json.dump(dict(plan=digest(ORDER / 'frozen.json'), pairs=digest(PAIRS), diagnosis=diagnosis,
                       teacher_retention=retention, cases=cases, unique_states=len(cache),
                       clear=len(clear), winners=Counter(r['winner'] for r in clear), correct=summary),
                  stream, allow_nan=False)


if __name__ == '__main__':
    main()
