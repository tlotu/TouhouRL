"""Fit the existing ranker to robust fixed-length demonstrations and replay complete held episodes."""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from scripts.audit_departure_handoffs import FROZEN
from scripts.collect_added_departures import LIVE
from scripts.compare_verified_order import (CoverageEnv, MOTION, fingerprint, load_capture, load_models,
                                           load_worker, rollout, summarize)
from scripts.evaluate_idle_departure_gate import DepartureOrder
from scripts.train_budget_first_miss import train
from scripts.train_replay_hrl import digest


def demonstrations(data):
    rows = []
    for root in data['roots']:
        runs = root['runs']
        if len(runs) != 2:
            raise ValueError('Expected one continuation per input delay')
        if not all(r['baseline']['outcome'] != 'trace_end' and len(r['steps']) == 16
                   and r['steps'][-1].get('handoff', {}).get('outcome') == 'trace_end'
                   and r['steps'][-1]['after'] == r['start'] + 64 for r in runs):
            continue
        for run in runs:
            for s in run['steps']:
                rows.append(dict(features=s['features'], legal=[a in s['ranking'] for a in range(9)],
                                 teacher=s['action'], group=root['state']['fingerprint']))
    return rows


def selection_metrics(model, rows):
    if not rows:
        return {}
    x = torch.tensor([r['features'] for r in rows])
    legal = torch.tensor([r['legal'] for r in rows])
    target = torch.tensor([r['teacher'] for r in rows])
    with torch.no_grad():
        scores = model(x).masked_fill(~legal, -torch.inf)
        top = scores.argsort(descending=True, stable=True)[:, :2]
    return dict(n=len(rows), first=int((top[:, 0] == target).sum()),
                pair=int((top == target[:, None]).any(dim=1).sum()))


def paired_replay(ep, worker, cases, gate, base, candidate):
    class Conditional(DepartureOrder):
        pass
    Conditional.gate = gate
    results = []
    for c in cases:
        anchor = CoverageEnv([ep], worker, verify=True)
        anchor.reset(seed=0, options=dict(episode=0, frame=c['start'], delay=c['delay']))
        r = dict(episode=ep.number, start=c['start'], delay=c['delay'])
        for name, model in [('baseline', base), ('student', candidate)]:
            run = rollout(anchor, c['delay'], model, env_class=Conditional)
            r[name] = summarize(run)
        if any(r['baseline'][k] != c['expanded'][k] for k in ('end','outcome','frames')):
            raise ValueError('Frozen comparator did not reproduce')
        results.append(r)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    models, hashes = load_models()
    base = models['motion']
    gates = json.loads(FROZEN.read_text())
    plan = json.loads((MOTION/'frozen.json').read_text())
    paths = [Path(f'runs/hrl-young-cross-episode-teacher-{name}-001.json') for name in ('planner', 'timing')]
    sources = [json.loads(path.read_text()) for path in paths]
    if any(s['frozen'] != digest(FROZEN) for s in sources) or gates['model'] != hashes['motion']:
        raise ValueError('Teacher or student changed')
    rows = [r for src in sources for r in demonstrations(src)]
    anchors = MOTION/'labels.json'
    if digest(anchors) != plan['labels']:
        raise ValueError('Retention inputs changed')
    retention = [dict(r, imitate=False, group='retention') for r in json.loads(anchors.read_text())]
    fitted = {}
    def fit_without(episode):
        key = episode if any(r['group'] == episode for r in rows) else None
        if key not in fitted:
            fit_rows = [r for r in rows if r['group'] != key]
            if not fit_rows:
                raise ValueError('No independent demonstration left in fold')
            fitted[key], _ = train(base, retention + fit_rows)
        return fitted[key]

    pooled = fit_without(None)
    checkpoint = args.output/'student.pt'
    torch.save(pooled.state_dict(), checkpoint)
    frozen = dict(teacher_sources={str(p):digest(p) for p in paths}, gate=digest(FROZEN),
                  parent=hashes['motion'], checkpoint=digest(checkpoint), retention=digest(anchors),
                  training_rows=Counter(r['group'] for r in rows), retention_rows=len(retention),
                  teacher_frames=64)
    (args.output/'frozen.json').write_text(json.dumps(frozen, indent=2))
    worker = load_worker()
    report = dict(training=[], held=[], ranks={})
    for name, src in zip(('planner','timing'), sources):
        archive_path = Path(f'runs/hrl-young-idle-legacy-review-{name}-001.json')
        if digest(archive_path) != src['archive']:
            raise ValueError('Training comparator changed')
        cases = json.loads(archive_path.read_text())['cases']
        for ep in load_capture(Path(src['source']), plan['worker'], include_legacy_shadows=True):
            if name == 'timing' and ep.number == 3:
                continue
            h = fingerprint(ep)
            candidate = fit_without(h)
            held = [r for r in rows if r['group']==h]
            report['ranks'][h] = {k:selection_metrics(m,held) for k,m in [('baseline',base),('student',candidate)]}
            chosen = [c for c in cases if c['episode']==ep.number and c['start'] in src['starts']]
            for r in paired_replay(ep, worker, chosen, gates['folds'][h], base, candidate):
                report['training'].append(dict(source=src['source'], **r))
    cases = json.loads(Path('runs/hrl-young-idle-legacy-review-live-001.json').read_text())['cases']
    pooled.load_state_dict(torch.load(checkpoint, weights_only=True))
    for ep in load_capture(LIVE, plan['worker'], budget_student=hashes['motion']):
        if fingerprint(ep) in gates['folds']:
            raise ValueError('Evaluation episode overlaps training')
        chosen = [c for c in cases if c['episode']==ep.number]
        report['held'].extend(paired_replay(ep, worker, chosen, gates['gate'], base, pooled))
    if len(report['training']) != 20 or len(report['held']) != 12:
        raise ValueError('Missing complete-trajectory comparison')
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
