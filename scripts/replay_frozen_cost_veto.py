"""Freeze a frame-cost veto on training labels and replay the archived comparison."""
import argparse
import json
from pathlib import Path

import torch

from scripts.collect_added_departures import LIVE
from scripts.evaluate_harmful_departures import (CoverageEnv, DIRECT, FIELDS, HarmVeto, MOTION, RIDGE,
                                                RUN, digest, fingerprint, fit_veto, load_capture, load_models,
                                                load_worker, prepare, save, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    prior_plan = Path('runs/hrl-young-protected-departures-unrestricted-frozen-001.json')
    plan = json.loads(prior_plan.read_text())
    checkpoint = RUN/'student.pt'
    if (plan['ranker'] != digest(checkpoint) or plan['capture'] != digest(LIVE)
            or plan['training'] != digest(DIRECT)):
        raise ValueError('Direct comparator inputs changed')
    rows, labels = [], {}
    for name in ('planner', 'timing'):
        path = Path(f'runs/hrl-young-harm-labels-{name}-001.json')
        source = json.loads(path.read_text())
        if source['direct'] != digest(DIRECT) or source['labels']:
            raise ValueError('Incorrect geometric labels')
        labels[str(path)] = digest(path)
        for group in source['episodes']:
            rows.extend(dict(fingerprint=group['fingerprint'], **r) for r in group['states'].values())
    gate = fit_veto(rows, 'frame-cost')
    frozen = out/'frozen.json'
    save(frozen, dict(gate=gate, ridge=RIDGE, fields=FIELDS, threshold=0.5, labels=labels,
                      ranker=plan['ranker'], direct=digest(prior_plan)))
    gate = json.loads(frozen.read_text())['gate']
    archive = Path('runs/hrl-young-harm-held-001.json')
    past = json.loads(archive.read_text())['rows']
    worker = load_worker()
    models, hashes = load_models()
    ranker = models['motion']
    ranker.load_state_dict(torch.load(checkpoint, weights_only=True))
    worker_hash = json.loads((MOTION/'frozen.json').read_text())['worker']
    train_groups = {r['fingerprint'] for r in rows}
    results = []
    for ep in load_capture(LIVE, worker_hash, budget_student=hashes['motion']):
        h = fingerprint(ep)
        cases = [c for c in past if c['fingerprint'] == h]
        if h in train_groups or len(cases) != 4:
            raise ValueError('Evaluation cohort changed')
        for c in cases:
            anchor = CoverageEnv([ep], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=c['start'], delay=c['delay']))
            row = dict(episode=ep.number, start=c['start'], delay=c['delay'], fingerprint=h, prior=c['candidate'])
            for name, rule in [('direct', None), ('cost', gate)]:
                env = prepare(anchor, ranker, rule, c['delay'], env_class=HarmVeto)
                while True:
                    _, _, done, _, info = env.step(0)
                    if done:
                        break
                row[name] = summary(env, info['outcome'])
            if row['direct'] != c['direct']:
                raise ValueError('Complete geometric rollout changed')
            results.append(row)
    if len(results) != len(past) or len(results) != 12:
        raise ValueError('Incomplete held cohort')
    save(out/'held.json', dict(frozen=digest(frozen), archive=digest(archive), rows=results))
    for name in ('direct', 'prior', 'cost'):
        print(name, sum(r[name]['outcome'] == 'trace_end' for r in results), sum(r[name]['frames'] for r in results))


if __name__ == '__main__':
    main()
