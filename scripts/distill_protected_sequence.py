"""Distill fixed demonstrations with top-two retention on complete parent trajectories."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_cross_episode_teacher import FeatureAudit
from scripts.audit_departure_handoffs import FROZEN
from scripts.audit_sequence_pilot_handoffs import PILOT
from scripts.collect_added_departures import LIVE
from scripts.compare_verified_order import (CoverageEnv, MOTION, fingerprint, load_capture, load_models,
                                           load_worker, restore, summarize)
from scripts.distill_cross_episode_teacher import demonstrations, paired_replay, selection_metrics
from scripts.train_budget_first_miss import train
from scripts.train_replay_hrl import digest


MARGIN = 0.25


def collect(ep, worker, base, gate, case, group):
    anchor = CoverageEnv([ep], worker, verify=True)
    anchor.reset(seed=0, options=dict(episode=0, frame=case['start'], delay=case['delay']))
    env, _ = restore(anchor, duration=None)
    env.__class__ = FeatureAudit
    env.fixed_delay, env.model, env.gate, env.audit = case['delay'], base, gate, []
    env._prepare()
    rows = []
    while env.choices:
        target = env.choices[0].route.actions[0]
        if target not in env.full_ranking[:2]:
            raise ValueError('Parent action is absent from its shortlist')
        rows.append(dict(features=env.student_input.tolist(), legal=[a in env.full_ranking for a in range(9)],
                         teacher=target, group=group, start=case['start'], delay=case['delay'], frame=env.frame))
        _, _, done, _, info = env.step(0)
        if done:
            result = summarize(dict(start=env.start, end=env.frame, outcome=info['outcome'], decisions=env.audit))
            if result != case['baseline'] or info['outcome'] != 'trace_end':
                raise ValueError('Parent trajectory differs from pilot')
            return rows
    raise ValueError('Expected a complete parent trajectory')


def protection(rows):
    distinct = {}
    for row in rows:
        key = (row['group'], np.asarray(row['features'], dtype=np.float32).tobytes(),
               tuple(row['legal']), row['teacher'])
        distinct[key] = row
    unique = list(distinct.values())
    counts = Counter(r['group'] for r in unique)
    if not unique:
        raise ValueError('Fold has no independent protection rows')
    return (torch.tensor([r['features'] for r in unique]), torch.tensor([r['legal'] for r in unique]),
            torch.tensor([r['teacher'] for r in unique]), torch.tensor([1/counts[r['group']] for r in unique]),
            MARGIN), counts


def replay(ep, worker, gate, base, candidate, cases):
    controls = [dict(c, expanded=c['baseline']) for c in cases]
    records = []
    for prior, current in zip(cases, paired_replay(ep, worker, controls, gate, base, candidate), strict=True):
        if prior['baseline'] != current['baseline']:
            raise ValueError('Pilot control differs')
        records.append(dict(**prior, protected=current['student']))
    return records


def summary(rows):
    result = {}
    for name in ('baseline', 'student', 'protected'):
        reached = lambda r: r['outcome'] == 'trace_end'
        result[name] = dict(endpoints=sum(reached(c[name]) for c in rows), frames=sum(c[name]['frames'] for c in rows),
                            gains=sum(reached(c[name]) and not reached(c['baseline']) for c in rows),
                            losses=sum(not reached(c[name]) and reached(c['baseline']) for c in rows))
    return result


def save(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    out = parser.parse_args().output
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    pilot = json.loads((PILOT/'frozen.json').read_text())
    archived = json.loads((PILOT/'report.json').read_text())
    gates = json.loads(FROZEN.read_text())
    models, hashes = load_models()
    base, worker = models['motion'], load_worker()
    plan = json.loads((MOTION/'frozen.json').read_text())
    anchors = MOTION/'labels.json'
    if (pilot['parent'] != hashes['motion'] or pilot['gate'] != digest(FROZEN)
            or pilot['retention'] != digest(anchors)):
        raise ValueError('Pilot inputs differ')
    retention = [dict(r, imitate=False, group='retention') for r in json.loads(anchors.read_text())]
    demos, old, episodes = [], [], {}
    for filename, checksum in pilot['teacher_sources'].items():
        if digest(Path(filename)) != checksum:
            raise ValueError('Demonstration archive changed')
        source = json.loads(Path(filename).read_text())
        demos.extend(demonstrations(source))
        for ep in load_capture(Path(source['source']), plan['worker'], include_legacy_shadows=True):
            cases = [c for c in archived['training'] if (c['source'], c['episode']) == (source['source'], ep.number)]
            if not cases:
                continue
            h = fingerprint(ep)
            if h in episodes:
                raise ValueError('Duplicate training episode')
            episodes[h] = ep, cases
            for c in cases:
                if c['baseline']['outcome'] == 'trace_end':
                    old.extend(collect(ep, worker, base, gates['folds'][h], c, h))
    if (len(episodes) != 5 or sum(len(cases) for _, cases in episodes.values()) != 20
            or Counter(r['group'] for r in demos) != pilot['training_rows'] or len(retention) != pilot['retention_rows']):
        raise ValueError('Pilot training cohort changed')
    labels = out/'protection.json'
    save(labels, old)

    def fit(excluded):
        constraint, counts = protection([r for r in old if r['group'] != excluded])
        rows = [r for r in demos if r['group'] != excluded]
        model, _ = train(base, retention + rows, top_two=constraint)
        return model, dict(protection=counts, demonstrations=Counter(r['group'] for r in rows))

    pooled, groups = fit(None)
    checkpoint = out/'student.pt'
    torch.save(pooled.state_dict(), checkpoint)
    frozen = dict(pilot=digest(PILOT/'frozen.json'), report=digest(PILOT/'report.json'), margin=MARGIN,
                  protection=digest(labels), groups=groups, checkpoint=digest(checkpoint))
    save(out/'frozen.json', frozen)
    report = dict(training=[], held=[], folds={})
    for h, (ep, cases) in episodes.items():
        model, fold = fit(h)
        for label, rows in [('old', old), ('teacher', demos)]:
            subset = [r for r in rows if r['group'] == h]
            fold[label] = {k: selection_metrics(m, subset) for k, m in [('baseline', base), ('protected', model)]}
        report['folds'][h] = fold
        results = replay(ep, worker, gates['folds'][h], base, model, cases)
        report['training'].extend(results)
        print(cases[0]['source'], ep.number, summary(results), flush=True)
    report['training_summary'] = summary(report['training'])
    print('Training:', report['training_summary'], flush=True)
    if digest(checkpoint) != frozen['checkpoint']:
        raise ValueError('Frozen checkpoint changed')
    pooled.load_state_dict(torch.load(checkpoint, weights_only=True))
    for ep in load_capture(LIVE, plan['worker'], budget_student=hashes['motion']):
        if fingerprint(ep) in gates['folds']:
            raise ValueError('Held episode overlaps training')
        cases = [c for c in archived['held'] if c['episode'] == ep.number]
        report['held'].extend(replay(ep, worker, gates['gate'], base, pooled, cases))
    if len(report['held']) != len(archived['held']) or len(report['held']) != 12:
        raise ValueError('Missing evaluation cases')
    report['held_summary'] = summary(report['held'])
    print('Held:', report['held_summary'], flush=True)
    save(out/'report.json', report)


if __name__ == '__main__':
    main()
