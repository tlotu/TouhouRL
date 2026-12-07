"""Hold out each new episode's pair labels, then freeze the pooled candidate."""
import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from scripts.probe_budget_down_turn import DOWN, DIAGONAL, PAIRS, ORDER, margin
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.train_budget_first_miss import ranking, train
from scripts.train_budget_order_pairs import pairs
from scripts.train_replay_hrl import digest


def teacher_hits(model, labels):
    top = [ranking(model, np.asarray(r['features'], np.float32), r['legal']) for r in labels]
    return dict(n=len(labels), first=sum(t[0] == r['training_target'] for t, r in zip(top, labels)),
                two=sum(r['training_target'] in t for t, r in zip(top, labels)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('probe', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    plan_path = ORDER / 'frozen.json'
    plan = json.loads(plan_path.read_text())
    probe = json.loads(args.probe.read_text())
    if (probe['plan'] != digest(plan_path) or probe['pairs'] != digest(PAIRS)
            or digest(ORDER / 'labels.json') != plan['labels']):
        raise ValueError('Probe sources changed')
    labels = json.loads((ORDER / 'labels.json').read_text())
    teacher = [r for r in labels if r.get('preference') == 'teacher']
    old = json.loads(PAIRS.read_text())['rows']
    extra = {}
    for c in probe['cases']:
        for r in c['rows']:
            if r['winner'] is not None:
                extra.setdefault((r['source'], r['episode']), []).append(r)
    parent = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    base = load_student(PREVIOUS, parent['checkpoint'], plan['parent'], plan['inputs'])
    ordered = load_student(ORDER, 'student.pt', plan['checkpoint'], plan['inputs'])
    # A repeated feature vector carries a single vote for the same pair.
    # Keep episode membership for the leave-one-episode-out test.
    for ep, rs in extra.items():
        unique = {}
        for r in rs:
            key = (r['frame'], tuple(r['position']), np.array(r['features'], np.float32).tobytes(), r['winner'])
            unique[key] = r
        extra[ep] = list(unique.values())
    def fit(held):
        new = [dict(r, base=DOWN, filtered=DIAGONAL) for ep, rs in extra.items() if ep != held for r in rs]
        examples, conflicts = pairs(old + new)
        model, _ = train(base, labels, examples)
        return model, len(examples[1]), conflicts
    folds = []
    for ep, rs in extra.items():
        model, size, conflicts = fit(ep)
        x = torch.tensor([r['features'] for r in rs])
        decisions = []
        for r, before, after in zip(rs, margin(ordered, x), margin(model, x)):
            decisions.append(dict(frame=r['frame'], winner=r['winner'], previous=before, expanded=after))
        folds.append(dict(source=ep[0], episode=ep[1], fit_pairs=size, conflicts=conflicts,
                          decisions=decisions, teacher_hits=teacher_hits(model, teacher)))
    model, size, conflicts = fit(None)
    report = dict(folds=folds, expanded_pairs=size, conflicts=conflicts, teacher_hits=teacher_hits(model, teacher))
    for name in ('previous', 'expanded'):
        stats = Counter()
        for fold in folds:
            for r in fold['decisions']:
                win = r['winner']
                correct = r[name] > 0 if win == DOWN else r[name] < 0
                stats[f'n_{win}'] += 1
                stats[f'correct_{win}'] += int(correct)
        report[name] = stats
    out = args.output
    out.mkdir(exist_ok=False)
    copyfile(ORDER / 'labels.json', out / 'labels.json')
    checkpoint = out / 'student.pt'
    torch.save(model.state_dict(), checkpoint)
    plan.update(checkpoint=digest(checkpoint), reference_order_plan=digest(plan_path),
                down_turn_probe=digest(args.probe), expanded_pairs=size, conflicting_pairs=conflicts)
    (out / 'frozen.json').write_text(json.dumps(plan, indent=2))
    (out / 'held_pairs.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
