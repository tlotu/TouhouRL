"""Replay the first changed hold on archived fixed-pair trajectories."""
import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.audit_sequence_pilot_handoffs import advance, finish, match_state, selected
from scripts.audit_training_escape import fork_env
from scripts.check_fixed_pair_labels import ProbeOrder, fit_fold, inputs
from scripts.compare_verified_order import safer_choice, summarize
from scripts.label_fixed_pair_delays import (
    LabelAudit, MOTION, OUT, REFERENCE, anchor_at, digest, fingerprint, load_capture,
    load_nets, load_worker, prepare, read, save,
)


def restore_models(report, wanted):
    rows = []
    for name in ('cache', 'switch-guard'):
        path = OUT/f'paired-labels-{name}.json'
        if digest(path) != report['sources'][name]:
            raise ValueError('Label archive changed')
        for ep in read(path)['episodes']:
            rows.extend((ep['fingerprint'], r) for r in ep['roots'])
    groups = np.array([g for g, _ in rows])
    x = np.array([inputs(r['features'], r['geometry']['0'], r['geometry']['3']) for _, r in rows])
    y = np.sign([r['right_minus_idle'] for _, r in rows])
    models = {}
    for group in wanted:
        test = groups == group
        coef, intercept = fit_fold(x, y, groups, test)
        archived = sorted((r for r in report['folds'] if r['group'] == group), key=lambda r: r['root'])
        np.testing.assert_allclose(x[test] @ coef + intercept, [r['scores'] for r in archived], rtol=0, atol=1e-12)
        models[group] = type('HeldOutProbe', (ProbeOrder,), dict(coef=coef, intercept=intercept))
    return models


def common(left, right):
    match_state(left, right)
    np.testing.assert_array_equal(left.student_input, right.student_input)
    for k in ('shortlist', 'checked', 'geometry'):
        if left.audit[-1].get(k) != right.audit[-1].get(k):
            raise ValueError('Matched candidate search differs')


def first_difference(left, right):
    while True:
        common(left, right)
        a, b = selected(left), selected(right)
        if a != b:
            if {a,b} != {0,3}:
                raise ValueError('Expected a verified right/idle disagreement')
            return dict(frame=left.frame, parent=a, probe=b)
        if a is None or advance(left, a) or advance(right, b):
            raise ValueError('Expected another disagreement before termination')


def audit(ep, worker, model, cls, case):
    anchor = anchor_at(ep, worker, case)
    parent, repeated = [prepare(anchor, model, None, case['delay'], env_class=c) for c in (LabelAudit, cls)]
    first = first_difference(parent, repeated)
    # The fork already contains the verified decision. Switch its selector before
    # executing that hold so the very next decision belongs to the parent.
    once = fork_env(repeated)
    once.__class__ = LabelAudit
    if advance(once, first['probe']) or advance(repeated, first['probe']):
        raise ValueError('Unexpected terminal first intervention')
    second = first_difference(once, repeated)
    results = {}
    for name, env in [('parent', parent), ('once', once), ('repeated', repeated)]:
        result = finish(env)
        results[name] = {k:result[k] for k in ('end','outcome')}
    changes = [d['frame'] for d in repeated.audit if d.get('changed')]
    once_changes = [d['frame'] for d in once.audit if d.get('changed')]
    if (changes != case['changes'] or [first['frame'], second['frame']] != changes[:2]
            or once_changes != changes[:1] or results['parent'] != dict(end=case['original_end'], outcome='trace_end')
            or results['repeated'] != dict(end=case['end'], outcome=case['outcome'])):
        raise ValueError('Archived trajectory or handoff differs')
    return dict(**{k:case[k] for k in ('source','episode','group','start','delay')}, first=first,
                next_disagreement=second, repeated_change_frames=changes, **results)


def replay_once(ep, worker, model, cls, case):
    anchor = anchor_at(ep, worker, case)
    env = prepare(anchor, model, None, case['delay'], env_class=cls)
    first = None
    while True:
        decision = env.audit[-1]
        changed = decision.get('changed', False)
        if changed:
            if first is not None:
                raise ValueError('Second intervention on a one-change path')
            original = safer_choice(decision['geometry'])
            action = selected(env)
            if {original, action} != {0, 3}:
                raise ValueError('Expected a right/idle intervention')
            first = dict(frame=env.frame, parent=original, probe=action)
            # The current choice is already verified. Plan the next hold as the parent.
            env.__class__ = LabelAudit
        _, _, done, _, info = env.step(0)
        if changed and (env.history[-1]['frame'], env.history[-1]['request']) != (first['frame'], first['probe']):
            raise ValueError('First intervention was not executed')
        if done:
            break
    result = summarize(dict(start=env.start, end=env.frame, outcome=info['outcome'], decisions=env.audit))
    changes = [d['frame'] for d in env.audit if d.get('changed')]
    if changes != case['changes'][:1]:
        raise ValueError('First divergence differs from the archived policy')
    once = {k:result[k] for k in ('end','outcome')}
    parent = dict(end=case['original_end'], outcome=case['original_outcome'])
    repeated = dict(end=case['end'], outcome=case['outcome'])
    if (not changes and once != parent) or (len(case['changes']) <= 1 and once != repeated):
        raise ValueError('Unchanged decisions produced a different endpoint')
    return dict(**{k:case[k] for k in ('source','episode','group','start','delay')}, first=first,
                decisions=result['decisions'], parent=parent, repeated=repeated, once=once)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all-paths', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = OUT/'paired-label-check.json'
    report = read(path)
    lost = [c for c in report['paths'] if c['original_outcome']=='trace_end' and c['outcome']!='trace_end']
    cases = report['paths'] if args.all_paths else lost
    models = restore_models(report, {c['group'] for c in cases})
    parent, worker = load_nets()['parent'], load_worker()
    worker_hash = read(MOTION/'frozen.json')['worker']
    records = []
    for src, checksum in read(REFERENCE)['sources'].items():
        if digest(Path(src)) != checksum:
            raise ValueError('Capture changed')
        for ep in load_capture(Path(src), worker_hash, cached_shadow=True):
            for c in (r for r in cases if (r['source'],r['episode']) == (src,ep.number)):
                if fingerprint(ep) != c['group']:
                    raise ValueError('Episode fingerprint differs')
                run = replay_once if args.all_paths else audit
                row = run(ep, worker, parent, models[c['group']], c)
                records.append(row)
                print(ep.number, c['start'], c['delay'], row['once'], flush=True)
    if len(records) != len(cases):
        raise ValueError('Incomplete replay cohort')
    if args.all_paths:
        keys = {(r['group'], r['start'], r['delay']):r for r in records}
        if len(keys) != 56 or len(models) != 14:
            raise ValueError('Full cohort differs')
        losses = OUT/'first-change-losses.json'
        previous = read(losses)
        if previous['reference'] != digest(path) or len(previous['paths']) != 8:
            raise ValueError('Previous loss archive differs')
        for old in previous['paths']:
            row = keys[old['group'],old['start'],old['delay']]
            if any(old[k] != row[k] for k in ('parent','once','repeated','first')):
                raise ValueError('Previous loss replay differs')
        save(OUT/'first-change-all.json', dict(reference=digest(path), losses=digest(losses), paths=records))
        return
    if len(records) != 8:
        raise ValueError('Loss cohort differs')
    save(OUT/'first-change-losses.json', dict(reference=digest(path), paths=records))


if __name__ == '__main__':
    main()
