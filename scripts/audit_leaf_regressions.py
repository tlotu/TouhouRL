"""Cross first actions and continuation policies on all lost leaf-distillation completions."""
import argparse
from pathlib import Path

import torch

from scripts.audit_departure_handoffs import start_forced_hold
from scripts.audit_protected_departures import branch
from scripts.audit_sequence_pilot_handoffs import advance, inspect, match_state, prepare, selected
from scripts.distill_leaf_handoffs import (
    EXPANSION, OUT, TeacherAudit, anchor_at, checked_plan, digest, fingerprint, load_capture, load_worker, parent,
    read, save,
)


def follow_student(old, new, on_difference):
    """Keep both policies at the student's state, including its terminal decision."""
    while True:
        match_state(old, new)
        a, b = selected(old), selected(new)
        if a != b:
            on_difference(old, new)
        if b is None:
            _, _, done, _, info = new.step(0)
            if not done:
                raise ValueError('Empty student shortlist did not end replay')
            return dict(end=new.frame, outcome=info['outcome'])
        if a != b:
            old = start_forced_hold(old, b, new.fixed_delay)
        outcome = advance(new, b)
        if outcome != advance(old, b):
            raise ValueError('Matched action changed outcome')
        if outcome:
            return dict(end=new.frame, outcome=outcome)


def disagreement(old, new):
    return dict(frame=new.frame, baseline=selected(old), student=selected(new),
                baseline_pair=old.full_ranking[:2], student_pair=new.full_ranking[:2])


def student_path(ep, worker, case, models):
    delay = case['delay']
    anchor = anchor_at(ep, worker, case)
    old, new = [prepare(anchor, models[k], None, delay, env_class=TeacherAudit) for k in ('baseline','student')]
    trials, cache = [], {}

    def probe(left, right):
        row = disagreement(left, right)
        if row['baseline'] is not None:
            row.update(branch(right, row['baseline'], delay, cache))
        trials.append(row)

    endpoint = follow_student(old, new, probe)
    if endpoint != {k:case['student'][k] for k in endpoint}:
        raise ValueError('Student path endpoint changed')
    return dict(**case, fingerprint=fingerprint(ep), trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--student-path', action='store_true')
    scan = parser.parse_args().student_path
    torch.set_num_threads(1)
    output = OUT/('regression-student-path.json' if scan else 'regression-handoffs.json')
    if output.exists():
        raise ValueError('Output exists')
    checked_plan()
    frozen = read(OUT/'frozen.json')
    report = read(OUT/'report.json')
    frozen_hash = digest(OUT/'frozen.json')
    if frozen['plan'] != digest(OUT/'plan.json') or report['frozen'] != frozen_hash:
        raise ValueError('Evaluation inputs changed')
    expansion = read(EXPANSION/'plan.json')
    checksums, results = {}, []
    worker = load_worker()
    models = dict(baseline=parent(), student=parent())
    candidate = frozen['folds']['pooled']['models']['equivalent']
    checkpoint = OUT/candidate['path']
    if digest(checkpoint) != candidate['sha256']:
        raise ValueError('Student changed')
    models['student'].load_state_dict(torch.load(checkpoint, weights_only=True))
    for name in ('leaf', 'reuse'):
        path = OUT/f'replay-{name}.json'
        archive = read(path)
        checksums[name] = digest(path)
        if archive['frozen'] != frozen_hash:
            raise ValueError('Replay differs from frozen models')
        lost = [r for r in archive['paths'] if r['parent']['outcome'] == 'trace_end'
                and r['equivalent']['outcome'] != 'trace_end']
        source = expansion['sources'][name]
        capture = Path(source['path'])
        if digest(capture) != source['sha256']:
            raise ValueError('Capture changed')
        for ep in load_capture(capture, expansion['worker']):
            for r in (row for row in lost if row['episode'] == ep.number):
                if (r['fold'] != 'pooled' or r['fingerprint'] != fingerprint(ep)
                        or r['fingerprint'] in frozen['folds']['pooled']['training_groups']):
                    raise ValueError('Case or student fold differs')
                case = dict(source=name, episode=ep.number, start=r['start'], delay=r['delay'],
                            baseline=r['parent'], student=r['equivalent'])
                if scan:
                    row = student_path(ep, worker, case, models)
                else:
                    row = inspect(ep, worker, case, None, models, env_class=TeacherAudit)
                    first = row['prefixes'][0]
                    if first['frame'] != row['root']['frame'] or first['donor'] != row['root']['baseline']['action']:
                        raise ValueError('First intervention differs from natural divergence')
                results.append(row)
                print(name, ep.number, r['start'], r['delay'], 'complete', flush=True)
    if len(results) != report['cohorts']['all']['equivalent']['lost']:
        raise ValueError('Incomplete regression cohort')
    result = dict(frozen=frozen_hash, report=digest(OUT/'report.json'), replays=checksums, cases=results)
    if scan:
        origin = OUT/'regression-handoffs.json'
        control = read(origin)
        if control['frozen'] != frozen_hash or control['replays'] != checksums:
            raise ValueError('First intervention archive changed')
        for row, previous in zip(results, control['cases'], strict=True):
            first, ref = row['trials'][0], previous['prefixes'][0]
            if (any(row[k] != previous[k] for k in ('fingerprint','start','delay')) or
                    [first[k] for k in ('frame','end','outcome')] != [ref[k] for k in ('frame','end','outcome')]):
                raise ValueError('First intervention did not reproduce')
        result['first_handoffs'] = digest(origin)
    save(output, result)


if __name__ == '__main__':
    main()
