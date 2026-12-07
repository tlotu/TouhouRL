"""Evaluate a locked switch student on paired replays and common teacher states."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_budget_capture_ties import fingerprint
from scripts.audit_shadow_divergence import first_divergence
from scripts.correct_budget_ranker import PREVIOUS, load_student, trajectory_states
from scripts.train_budget_first_miss import SPLIT, inputs, load_worker, ranking
from scripts.train_budget_motion_delta import COLUMNS, CONTROL, TemporalStudentEnv, augment
from scripts.train_budget_ranker import CoverageEnv, StudentEnv, rollout
from scripts.train_replay_hrl import BASE, TEST, TRAIN, digest, load_capture


LIVE = Path('runs/laser-budget-student-live-001.jsonl')
COMPARISON = Path('runs/hrl-young-budget-live-comparison-001.json')


def teacher_hits(anchor, case, models, temporal=False):
    history = case['full']['history']
    first = first_divergence(case)
    states = trajectory_states(anchor, dict(decisions=history, history=history[:-1]))
    hits = {name: defaultdict(Counter) for name in models}
    last_features = None
    for movement, (view, obs) in zip(history, states):
        target = movement['request']
        features, legal = inputs(view, obs)
        previous, = {q.requested for q in view.belief}
        groups = ['all', 'hold' if previous == target else 'switch']
        if view.frame == first.get('frame'):
            groups.append('original_first_divergence')
        for name, model in models.items():
            x = augment(features, last_features) if temporal and name == 'candidate' else features
            top = ranking(model, x, legal)
            for group in groups:
                hits[name][group].update(n=1, top1=int(top[0] == target), top2=int(target in top))
        last_features = features
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    folder = parser.parse_args().candidate
    output = folder / 'evaluation.json'
    if output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    plan = json.loads((folder / 'frozen.json').read_text())
    split = json.loads(SPLIT.read_text())
    if digest(SPLIT) != plan['split'] or digest(BASE) != plan['worker']:
        raise ValueError('Evaluation reference changed')
    parent = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    models = dict(base=load_student(PREVIOUS, parent['checkpoint'], plan['parent'], plan['inputs']),
                  candidate=load_student(folder, 'student.pt', plan['checkpoint'], plan.get('candidate_inputs', plan['inputs'])))
    temporal = 'delta_columns' in plan
    if temporal:
        if tuple(plan['delta_columns']) != COLUMNS or digest(CONTROL / 'frozen.json') != plan['control_plan']:
            raise ValueError('Temporal control changed')
        control = json.loads((CONTROL / 'frozen.json').read_text())
        models['static'] = load_student(CONTROL, 'student.pt', control['checkpoint'], control['inputs'])
        control_rows = json.loads((CONTROL / 'evaluation.json').read_text())['cases']
        archived_static = {(c['source'], c['episode'], c['start'], c['delay']): c['candidate'] for c in control_rows}
    labels = folder / 'labels.json'
    if digest(labels) != plan['labels']:
        raise ValueError('Training labels changed')
    training_hits = {name: defaultdict(Counter) for name in models}
    for r in json.loads(labels.read_text()):
        for name, model in models.items():
            x = np.asarray(r['features'], dtype=np.float32)
            top = ranking(model, x if name == 'candidate' else x[:, :plan['inputs']], r['legal'])
            if name == 'base' and top != r['top']:
                raise ValueError('Recorded training shortlist differs')
            training_hits[name][r['group']].update(n=1, top1=int(top[0] == r['teacher']),
                                                    top2=int(r['teacher'] in top))
            if 'training_target' in r:
                target = r['training_target']
                training_hits[name]['preferred_' + r['preference']].update(
                    n=1, top1=int(top[0] == target), top2=int(target in top))
    worker = load_worker()
    seen = set(plan['train_hashes'])
    for path in TRAIN:
        seen.update(fingerprint(ep) for ep in load_capture(path, plan['worker']))
    datasets = []
    sources = {}
    for source, checksum in split['sources'].items():
        ids = {r['episode'] for r in split['splits'] if r['source'] == source and r['split'] == 'validation'}
        path = Path(source)
        if digest(path) != checksum:
            raise ValueError('Development capture changed')
        sources[source] = checksum
        datasets.extend(('development', e) for e in load_capture(path, plan['worker'], cached_shadow=True)
                        if e.number in ids)
    for group, path, kwargs in [('input_profile', TEST, {}), ('live', LIVE, dict(budget_student=plan['parent']))]:
        sources[str(path)] = digest(path)
        datasets.extend((group, e) for e in load_capture(path, plan['worker'], **kwargs))
    comp = json.loads(COMPARISON.read_text())
    if comp['capture_sha256'] != sources[str(LIVE)] or comp['student_sha256'] != plan['parent']:
        raise ValueError('Live comparison changed')
    reference = {(c['episode'], c['start'], c['delay']): c for c in comp['rows']}
    cases, skipped = [], []
    for group, ep in datasets:
        ep_hash = fingerprint(ep)
        if ep_hash in seen:
            raise ValueError('Evaluation episode overlaps another episode')
        seen.add(ep_hash)
        for start in plan['eval_starts']:
            if start not in ep.priors:
                skipped.append([group, ep.number, start])
                continue
            for delay in plan['eval_delays']:
                anchor = CoverageEnv([ep], worker, verify=True)
                anchor.reset(seed=0, options=dict(episode=0, frame=start, delay=delay))
                case = dict(group=group, source=ep.source, episode=ep.number, episode_hash=ep_hash,
                            start=start, delay=delay, limit=ep.end)
                for name, model in models.items():
                    env_class = TemporalStudentEnv if temporal and name == 'candidate' else StudentEnv
                    run = rollout(anchor, delay, model, env_class=env_class)
                    decisions = run['decisions']
                    if any(len(d['shortlist']) > 2 or d['checked'] > 20 for d in decisions):
                        raise ValueError('Search budget exceeded')
                    if group == 'live' and name == 'base':
                        archived = reference[ep.number, start, delay]['student']
                        if archived['history'] != run['history'] or archived['outcome'] != run['outcome']:
                            raise ValueError('Original live replay differs')
                    if name == 'static':
                        archived = archived_static[ep.source, ep.number, start, delay]
                        if any(archived[k] != run[k] for k in ('outcome', 'end')):
                            raise ValueError('Static control replay differs')
                    case[name] = dict(end=run['end'], outcome=run['outcome'], min_gap=run['min_clearance_px'],
                                      ms=[d['ms'] for d in decisions])
                if group == 'live':
                    case['teacher_hits'] = teacher_hits(anchor, reference[ep.number, start, delay], models, temporal)
                cases.append(case)
                print(group, ep.number, start, delay, case['base']['end'], case['candidate']['end'], flush=True)
    summary = {}
    for group in sorted({c['group'] for c in cases}):
        subset = [c for c in cases if c['group'] == group]
        totals = {}
        for name in models:
            timings = [ms for c in subset for ms in c[name]['ms']]
            totals[name] = dict(completed=sum(c[name]['outcome'] == 'trace_end' for c in subset),
                                frames=sum(c[name]['end'] - c['start'] for c in subset),
                                planner_p95_ms=float(np.percentile(timings, 95)))
        deltas = [c['candidate']['end'] - c['base']['end'] for c in subset]
        totals.update(pairs=len(subset), longer=sum(d > 0 for d in deltas), shorter=sum(d < 0 for d in deltas),
                      regained=sum(c['candidate']['outcome'] == 'trace_end' and c['base']['outcome'] != 'trace_end'
                                   for c in subset),
                      lost=sum(c['base']['outcome'] == 'trace_end' and c['candidate']['outcome'] != 'trace_end'
                               for c in subset))
        if group == 'live':
            hits = {name: defaultdict(Counter) for name in models}
            for c in subset:
                for name in models:
                    for key, counts in c['teacher_hits'][name].items():
                        hits[name][key].update(counts)
            totals['teacher_hits'] = hits
        summary[group] = totals
    with output.open('x') as stream:
        json.dump(dict(checkpoint=plan['checkpoint'], sources=sources, comparison=digest(COMPARISON),
                       cases=cases, skipped=skipped, training_hits=training_hits, summary=summary),
                  stream, allow_nan=False)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
