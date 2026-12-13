"""Compare direct and one-future-correction preferences on episode-held-out rollouts."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts.audit_departure_handoffs import start_forced_hold
from scripts.audit_leaf_regressions import disagreement, follow_student
from scripts.audit_sequence_pilot_handoffs import advance, match_state, prepare, selected
from scripts.audit_training_escape import fork_env
from scripts.collect_added_departures import LIVE
from scripts.compare_verified_order import summarize
from scripts.distill_leaf_handoffs import (
    EXPANSION, OUT, RUN, MOTION, TeacherAudit, anchor_at, checked_plan, digest, fingerprint,
    load_capture, load_models, load_worker, parent, protection, read, save, train,
)


DEST = Path('runs/hrl-young-correction-credit-001')
PAIRS = OUT/'regression-two-corrections.json'
HELD = Path('runs/hrl-young-veto-context-pooled-001/held.json')
ARMS = ('direct', 'future')


def prior_model(fold):
    item = read(OUT/'frozen.json')['folds'][fold]['models']['equivalent']
    path = OUT/item['path']
    if digest(path) != item['sha256']:
        raise ValueError('Starting model changed')
    model = parent()
    model.load_state_dict(torch.load(path, weights_only=True))
    return model


def endpoint(row):
    return row['outcome'] == 'trace_end', row['end']


def freeze():
    checked_plan()
    archive = read(PAIRS)
    if (archive['single'] != digest(OUT/'regression-student-path.json')
            or archive['frozen'] != digest(OUT/'frozen.json')
            or digest(LIVE) != read(Path('runs/hrl-young-protected-departures-unrestricted-frozen-001.json'))['capture']):
        raise ValueError('Replay evidence changed')
    inputs = [PAIRS, OUT/'frozen.json', OUT/'replay-leaf.json', OUT/'replay-reuse.json',
              RUN/'protection.json', MOTION/'labels.json', EXPANSION/'plan.json', LIVE, HELD]
    DEST.mkdir(exist_ok=False)
    save(DEST/'plan.json', dict(files={str(p):digest(p) for p in inputs}, arms=ARMS,
        states='all first and second disagreements in both failed single-correction episodes',
        first='either current action, with zero or at most one subsequent baseline action on its own path',
        second='matched direct terminal pair in both arms; no remaining credit',
        ties='zero preference weight', folds='remove all new labels of the evaluated episode',
        evaluation='all 24 leaf/reuse and 12 archived held paths; separate prior demonstration episodes',
        optimizer='same as previous ranker: AdamW 60 steps lr 0.0004; old top-two protection and retention'))


def capture_labels(name):
    plan = read(DEST/'plan.json')
    if digest(PAIRS) != plan['files'][str(PAIRS)]:
        raise ValueError('Pair archive changed')
    case, = (c for c in read(PAIRS)['cases'] if c['source'] == name)
    expansion = read(EXPANSION/'plan.json')
    source = expansion['sources'][name]
    path = Path(source['path'])
    if digest(path) != source['sha256']:
        raise ValueError('Capture changed')
    ep, = (e for e in load_capture(path, expansion['worker']) if fingerprint(e) == case['fingerprint'])
    delay = case['delay']
    anchor = anchor_at(ep, load_worker(), case)
    base, student = [prepare(anchor, m, None, delay, env_class=TeacherAudit) for m in (parent(),prior_model('pooled'))]
    rows = []

    def record(left, right, ref, origin, direct, future):
        observed = disagreement(left, right)
        if (observed != {k:ref[k] for k in observed} or right.position.tolist() != ref['position']
                or right.student_input.tolist() != left.student_input.tolist()):
            raise ValueError('Labeled decision differs')
        rows.append(dict(**observed, origin=origin, group=case['fingerprint'], features=right.student_input.tolist(),
                         direct=direct, future=future))

    firsts = iter(case['firsts'])

    def first(left, right):
        a = next(firsts)
        direct = [endpoint(a), endpoint(case['natural'])]
        # Keeping the current student action still permits one later correction on its original path.
        future = [max([direct[0], *[endpoint(b) for b in a['seconds'] if 'end' in b]]),
                  max([direct[1], *[endpoint(b) for b in case['firsts'] if b['frame'] > a['frame']]])]
        record(left, right, a, None, direct, future)
        old, new = fork_env(left), start_forced_hold(right, a['baseline'], delay)
        reason = advance(old, a['baseline'])
        if advance(new, a['baseline']) != reason:
            raise ValueError('Intervention mismatch')
        match_state(old, new)
        seconds = iter(a['seconds'])

        def second(later_base, later_student):
            b = next(seconds)
            values = [endpoint(b), endpoint(a)]
            record(later_base, later_student, b, a['frame'], values, values)

        end = dict(outcome=reason, end=new.frame) if reason else follow_student(old, new, second)
        if next(seconds, None) is not None or endpoint(end) != direct[0]:
            raise ValueError('One-correction branch differs')

    if endpoint(follow_student(base, student, first)) != endpoint(case['natural']) or next(firsts, None) is not None:
        raise ValueError('Natural branch differs')
    save(DEST/f'labels-{name}.json', dict(plan=digest(DEST/'plan.json'), rows=rows))


def sign(values):
    a,b = values
    return int(a > b) - int(a < b)


def order_data(rows, arm):
    # Average repeated observations of an identical input and directed pair before balancing episodes.
    table = {}
    for r in rows:
        x = torch.tensor(r['features'])
        others = [r['student']] if r['student'] is not None else r['student_pair']
        for b in others:
            a = r['baseline']
            if a == b:
                raise ValueError('Preference pair contains a duplicate')
            k = (r['group'], x.numpy().tobytes(), a, b)
            table.setdefault(k, (x, []))[1].append(sign(r[arm]))
    counts = Counter(k[0] for k in table)
    xs, winners, others, weights = [], [], [], []
    for (group, _, a, b), (x, signs) in table.items():
        mean = sum(signs) / len(signs)
        xs.append(x)
        winners.append(a if mean >= 0 else b)
        others.append(b if mean >= 0 else a)
        weights.append(abs(mean) * len(table) / (counts[group] * len(counts)))
    return (torch.stack(xs), torch.tensor(winners), torch.tensor(others)), torch.tensor(weights)


def fit():
    plan = read(DEST/'plan.json')
    if any(digest(Path(p)) != h for p,h in plan['files'].items()):
        raise ValueError('Frozen inputs differ')
    prior = read(OUT/'frozen.json')
    rows, sources = [], {}
    for name in ('leaf','reuse'):
        path = DEST/f'labels-{name}.json'
        data = read(path)
        if data['plan'] != digest(DEST/'plan.json'):
            raise ValueError('Label plan differs')
        rows.extend(data['rows'])
        sources[name] = digest(path)
    retention = [dict(r, group='retention', imitate=False) for r in read(MOTION/'labels.json')]
    history = read(RUN/'protection.json')
    new_groups = {r['group'] for r in rows}
    folds = {}
    for h in sorted(new_groups | set(prior['folds'])):
        group = h if h in prior['folds'] else 'pooled'
        start = prior_model(group)
        labels = [r for r in rows if r['group'] != h]
        constraint = protection([r for r in history if r['group'] != h])[0]
        fold = dict(initial=group, training=sorted({r['group'] for r in labels}), models={})
        for arm in ARMS:
            pairs, weights = order_data(labels, arm)
            model, _ = train(start, retention, order_pairs=pairs, order_weights=weights, top_two=constraint)
            path = DEST/f'{h}-{arm}.pt'
            if path.exists():
                raise ValueError('Checkpoint exists')
            torch.save(model.state_dict(), path)
            fold['models'][arm] = dict(path=path.name, sha256=digest(path), pairs=len(weights),
                                       active=int((weights > 0).sum()))
        folds[h] = fold
    save(DEST/'frozen.json', dict(plan=digest(DEST/'plan.json'), sources=sources, folds=folds))


def replay(anchor, model, delay, lookup):
    env = prepare(anchor, model, None, delay, env_class=TeacherAudit)
    visits = []
    while True:
        key = (env.frame, env.student_input.tobytes())
        if key in lookup:
            visits.append(dict(frame=env.frame, labels=lookup[key], action=selected(env), pair=env.full_ranking[:2]))
        _, _, done, _, info = env.step(0)
        if done:
            return summarize(dict(start=env.start, end=env.frame, outcome=info['outcome'], decisions=env.audit)), visits


def evaluate(name):
    frozen = read(DEST/'frozen.json')
    plan = read(DEST/'plan.json')
    if frozen['plan'] != digest(DEST/'plan.json'):
        raise ValueError('Evaluation plan changed')
    expansion = read(EXPANSION/'plan.json')
    kwargs = {}
    if name == 'held':
        path = LIVE
        archive = HELD
        cases = read(archive)['rows']
        kwargs['budget_student'] = load_models()[1]['motion']
        checksum = plan['files'][str(path)]
    else:
        source = expansion['sources'][name]
        path, checksum = Path(source['path']), source['sha256']
        archive = OUT/f'replay-{name}.json'
        cases = read(archive)['paths']
    if digest(path) != checksum or digest(archive) != plan['files'][str(archive)]:
        raise ValueError('Evaluation capture changed')
    labels = {}
    for source, h in frozen['sources'].items():
        label_file = DEST/f'labels-{source}.json'
        if digest(label_file) != h:
            raise ValueError('Label archive changed')
        for i,r in enumerate(read(label_file)['rows']):
            key = (r['frame'], np.asarray(r['features'], np.float32).tobytes())
            labels.setdefault(r['group'], {}).setdefault(key, []).append(i)
    results, worker = [], load_worker()
    for ep in load_capture(path, expansion['worker'], **kwargs):
        h = fingerprint(ep)
        fold = frozen['folds'].get(h, frozen['folds']['pooled'])
        if h in fold['training'] or h in read(OUT/'frozen.json')['folds'][fold['initial']]['training_groups']:
            raise ValueError('Held labels in training fold')
        models = dict(baseline=parent(), prior=prior_model(fold['initial']))
        for arm, item in fold['models'].items():
            checkpoint = DEST/item['path']
            if digest(checkpoint) != item['sha256']:
                raise ValueError('Candidate changed')
            models[arm] = parent()
            models[arm].load_state_dict(torch.load(checkpoint, weights_only=True))
        local = [c for c in cases if c['fingerprint'] == h]
        if {(c['start'],c['delay']) for c in local} != {(s,d) for s in (0,340) for d in (0,1)} or len(local) != 4:
            raise ValueError('Incomplete episode')
        cohort = ('archived_holdout' if name == 'held' else 'new_label_episodes' if h in labels
                  else 'previous_demo_episodes' if fold['initial'] != 'pooled' else 'other_controls')
        for c in local:
            anchor = anchor_at(ep, worker, c)
            row = dict(source=name, episode=ep.number, fingerprint=h, start=c['start'], delay=c['delay'],
                       cohort=cohort, visits={})
            for arm, model in models.items():
                row[arm], row['visits'][arm] = replay(anchor, model, c['delay'], labels.get(h, {}))
            if (row['baseline'] != c['direct' if name == 'held' else 'parent']
                    or (name != 'held' and row['prior'] != c['equivalent'])):
                raise ValueError('Archived control differs')
            results.append(row)
        print(name, ep.number, cohort, flush=True)
    if len(results) != 12:
        raise ValueError('Incomplete capture')
    save(DEST/f'eval-{name}.json', dict(frozen=digest(DEST/'frozen.json'), paths=results))


def report():
    paths = []
    for name in ('leaf','reuse','held'):
        shard = read(DEST/f'eval-{name}.json')
        if shard['frozen'] != digest(DEST/'frozen.json'):
            raise ValueError('Evaluation used different weights')
        paths.extend(shard['paths'])
    cohorts = {k:[r for r in paths if r['cohort'] == k] for k in {r['cohort'] for r in paths}}
    cohorts['primary'] = [r for r in paths if r['cohort'] != 'previous_demo_episodes']
    cohorts['all'] = paths
    stats = {}
    for cohort, rows in cohorts.items():
        stats[cohort] = {}
        for arm in ('baseline','prior',*ARMS):
            won = lambda r,k: r[k]['outcome'] == 'trace_end'
            stats[cohort][arm] = dict(paths=len(rows), complete=sum(won(r,arm) for r in rows),
                frames=sum(r[arm]['frames'] for r in rows), versus={
                    cmp:dict(rescued=sum(won(r,arm) and not won(r,cmp) for r in rows),
                             lost=sum(won(r,cmp) and not won(r,arm) for r in rows))
                    for cmp in ('baseline','prior','direct')})
    changes = []
    for name in ('leaf','reuse'):
        for r in read(DEST/f'labels-{name}.json')['rows']:
            if sign(r['direct']) != sign(r['future']):
                changes.append({k:r[k] for k in ('group','origin','frame','baseline','student','direct','future')})
    targets = []
    for case in read(PAIRS)['cases']:
        row, = (r for r in paths if (r['fingerprint'],r['start'],r['delay'])
                == (case['fingerprint'],case['start'],case['delay']))
        labels = read(DEST/f"labels-{case['source']}.json")['rows']
        arms = {}
        for arm in ('baseline','prior',*ARMS):
            matched = {i for v in row['visits'][arm] for i in v['labels'] if v['action'] == labels[i]['baseline']}
            executed = []
            for first in case['firsts']:
                for second in first['seconds']:
                    if second.get('outcome') != 'trace_end':
                        continue
                    keys = {(None, first['frame']), (first['frame'], second['frame'])}
                    if keys <= {(labels[i]['origin'],labels[i]['frame']) for i in matched}:
                        executed.append([first['frame'], second['frame']])
            arms[arm] = dict(end=row[arm]['end'], outcome=row[arm]['outcome'],
                             matched_winning_actions_on_both_inputs=executed)
        targets.append(dict(source=case['source'], episode=case['episode'], start=case['start'],
                            delay=case['delay'], arms=arms))
    save(DEST/'report.json', dict(frozen=digest(DEST/'frozen.json'), cohorts=stats, changed_preferences=changes,
                                  targets=targets))
    print(stats['primary'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze','label-leaf','label-reuse','fit','leaf','reuse','held','report'])
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    if stage == 'freeze':
        freeze()
    elif stage == 'fit':
        fit()
    elif stage == 'report':
        report()
    elif stage in ('leaf','reuse','held'):
        evaluate(stage)
    else:
        capture_labels(stage.split('-')[1])
