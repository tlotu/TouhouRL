"""Change only first-miss supervision using paired continuation returns."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from scripts.audit_first_miss_returns import ARCHIVE
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.train_budget_first_miss import train
from scripts.train_replay_hrl import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('returns', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    frozen = json.loads((ARCHIVE / 'frozen.json').read_text())
    labels = ARCHIVE / 'labels.json'
    report = json.loads(args.returns.read_text())
    if (digest(labels) != report['labels'] or report['labels'] != frozen['labels']
            or report['student'] != frozen['parent'] or report['split'] != frozen['split']):
        raise ValueError('Training inputs differ')
    rows = json.loads(labels.read_text())
    def root(row):
        return tuple(row[k] for k in ('source', 'episode', 'start', 'frame'))
    outcomes = {root(r): r for r in report['rows']}
    if len(outcomes) != len(report['rows']):
        raise ValueError('Duplicate root')
    selected = Counter()
    for row in rows:
        if row['group'] != 'first_miss':
            continue
        result = outcomes.pop(root(row))
        if row['teacher'] != result['teacher'] or row['top'] != result['shortlist']:
            raise ValueError('Action labels differ')
        pref = result['preference']
        selected[pref] += 1
        row['preference'] = pref
        row['imitate'] = pref in ('student', 'teacher')
        if row['imitate']:
            row['training_target'] = result[pref]
    if outcomes or not selected['teacher']:
        raise ValueError('Incomplete paired labels or no positive examples')
    parent = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    base = load_student(PREVIOUS, parent['checkpoint'], frozen['parent'], frozen['inputs'])
    out = args.output
    out.mkdir(exist_ok=False)
    model, distinct = train(base, rows)
    if distinct != frozen['distinct']:
        raise ValueError('Training observations differ')
    labels = out / 'labels.json'
    labels.write_text(json.dumps(rows, allow_nan=False))
    checkpoint = out / 'student.pt'
    torch.save(model.state_dict(), checkpoint)
    frozen.update(labels=digest(labels), checkpoint=digest(checkpoint), returns_sha256=digest(args.returns),
                  reference_plan=digest(ARCHIVE / 'frozen.json'), first_miss_preferences=selected)
    (out / 'frozen.json').write_text(json.dumps(frozen, indent=2))


if __name__ == '__main__':
    main()
