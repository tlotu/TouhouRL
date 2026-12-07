"""Add one group of measured pairwise preferences to the locked first-miss fit."""
import argparse
from collections import defaultdict, Counter
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from scripts.collect_budget_order_pairs import AUDIT, FILTERED
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.audit_budget_capture_ties import fingerprint
from scripts.train_budget_first_miss import SPLIT, load_worker, train, ranking
from scripts.train_budget_ranker import CoverageEnv, rollout
from scripts.train_replay_hrl import digest, load_capture


def pairs(rows):
    # The scorer cannot resolve opposite labels for identical features and actions.
    groups = defaultdict(set)
    for r in rows:
        if 'winner' in r:
            actions = tuple(sorted((r['base'], r['filtered'])))
            key = (np.array(r['features'], dtype=np.float32).tobytes(), actions)
            groups[key].add(r['winner'])
    x, winners, others = [], [], []
    conflicts = 0
    for (bits, actions), votes in groups.items():
        votes = votes - {None}
        if len(votes) > 1:
            conflicts += 1
        if len(votes) != 1:
            continue
        winner, = votes
        other, = (a for a in actions if a != winner)
        x.append(np.frombuffer(bits, np.float32).reshape(9, -1))
        winners.append(winner)
        others.append(other)
    if not x:
        raise ValueError('No supported preferences')
    return (torch.from_numpy(np.stack(x)), torch.tensor(winners), torch.tensor(others)), conflicts


def metrics(model, examples, rows):
    features, winner, other = examples
    with torch.inference_mode():
        scores = model(features)
    idx = torch.arange(len(winner))
    coverage = defaultdict(Counter)
    for r in rows:
        x = np.array(r['features'], dtype=np.float32)
        top = ranking(model, x, r['legal'])
        coverage['first' if r['offset'] == 0 else 'following'].update(
            n=1, base_top1=int(top[0] == r['base']), base_top2=int(r['base'] in top))
    return dict(preferred_above_other=int((scores[idx, winner] > scores[idx, other]).sum()),
                pairs=len(winner), baseline_action=coverage)


def completed_training_paths(cases, model, plan, split):
    results = []
    worker = load_worker()
    for source, checksum in split['sources'].items():
        if digest(Path(source)) != checksum:
            raise ValueError('Training source changed')
        episodes = {e.number: e for e in load_capture(Path(source), plan['worker'], cached_shadow=True)}
        for c in (c for c in cases if c['source'] == source):
            ep = episodes[c['episode']]
            if fingerprint(ep) != c['episode_hash'] or c['episode_hash'] not in plan['train_hashes']:
                raise ValueError('Unexpected training episode')
            anchor = CoverageEnv([ep], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=c['start'], delay=c['delay']))
            run = rollout(anchor, c['delay'], model)
            if any(len(d['shortlist']) > 2 or d['checked'] > 20 for d in run['decisions']):
                raise ValueError('Training replay exceeded search budget')
            origin = {k: c[k] for k in ('source', 'episode', 'start', 'delay')}
            results.append(dict(**origin, base=c['base'], filtered=c['candidate'],
                                candidate={k: run[k] for k in ('end', 'outcome')}))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pairs', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = json.loads((FILTERED / 'frozen.json').read_text())
    archive = json.loads(args.pairs.read_text())
    labels = FILTERED / 'labels.json'
    if (digest(SPLIT) != plan['split'] or archive['audit'] != digest(AUDIT) or archive['checkpoint'] != plan['checkpoint']
            or digest(labels) != plan['labels']):
        raise ValueError('Frozen inputs differ')
    cases = [c for c in json.loads(AUDIT.read_text())['rows'] if c['group'] == 'training']
    split = json.loads(SPLIT.read_text())
    origins = {tuple(c[k] for k in ('source', 'episode', 'start', 'delay')) for c in cases}
    if any(tuple(r[k] for k in ('source', 'episode', 'start', 'delay')) not in origins for r in archive['rows']):
        raise ValueError('Non-training origin')
    rows = json.loads(labels.read_text())
    examples, conflicts = pairs(archive['rows'])
    parent = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    base = load_student(PREVIOUS, parent['checkpoint'], plan['parent'], plan['inputs'])
    previous = load_student(FILTERED, 'student.pt', plan['checkpoint'], plan['inputs'])
    model, distinct = train(base, rows, examples)
    if distinct != plan['distinct']:
        raise ValueError('First-miss training groups differ')
    out = args.output
    out.mkdir(exist_ok=False)
    copyfile(labels, out / 'labels.json')
    checkpoint = out / 'student.pt'
    torch.save(model.state_dict(), checkpoint)
    plan.update(checkpoint=digest(checkpoint), filtered=archive['checkpoint'], pairs_sha256=digest(args.pairs),
                pair_weight=1 / len(distinct), conflicting_pairs=conflicts)
    (out / 'frozen.json').write_text(json.dumps(plan, indent=2))
    report = {name: metrics(m, examples, archive['rows']) for name, m in
              [('base', base), ('filtered', previous), ('candidate', model)]}
    report['rollouts'] = completed_training_paths(cases, model, plan, split)
    (out / 'training_pairs.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
