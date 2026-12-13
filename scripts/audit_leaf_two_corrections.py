"""Enumerate two baseline corrections on the student's conditional replay paths."""
from pathlib import Path

import torch

from scripts.audit_leaf_regressions import disagreement, follow_student, student_path
from scripts.audit_departure_handoffs import start_forced_hold
from scripts.audit_protected_departures import branch
from scripts.audit_sequence_pilot_handoffs import advance, match_state, prepare
from scripts.audit_training_escape import fork_env
from scripts.distill_leaf_handoffs import (
    EXPANSION, OUT, TeacherAudit, anchor_at, checked_plan, digest, fingerprint,
    load_capture, load_worker, parent, read, save,
)


def replay_pair(anchor, model, delay, steps):
    """Check the selected pair from the original anchor without using a suffix cache."""
    env = prepare(anchor, model, None, delay, env_class=TeacherAudit)
    pending = iter(steps)
    step = next(pending)
    while True:
        if step and env.frame == step['frame']:
            if (env.audit[-1]['shortlist'] != step['student_pair']
                    or env.position.tolist() != step['position']):
                raise ValueError('Pair replay reached a different decision')
            env = start_forced_hold(env, step['baseline'], delay)
            reason = advance(env, step['baseline'])
            step = next(pending, None)
        else:
            _, _, done, _, info = env.step(0)
            reason = info['outcome'] if done else None
        if reason:
            if step:
                raise ValueError('Pair replay missed an intervention')
            return dict(end=env.frame, outcome=reason)


def paired_trials(ep, worker, case, models):
    delay = case['delay']
    anchor = anchor_at(ep, worker, case)
    old, new = [prepare(anchor, models[k], None, delay, env_class=TeacherAudit) for k in ('baseline','student')]
    firsts, cache = [], {}

    def try_first(left, right):
        first = disagreement(left, right)
        firsts.append(first)
        if first['baseline'] is None:
            return
        action = first['baseline']
        base = fork_env(left)
        student = start_forced_hold(right, action, delay)
        reason = advance(base, action)
        if advance(student, action) != reason:
            raise ValueError('First hold differs')
        match_state(base, student)
        seconds = []

        def try_second(later_base, later_student):
            row = disagreement(later_base, later_student)
            row['position'] = later_student.position.tolist()
            if row['baseline'] is not None:
                row.update(branch(later_student, row['baseline'], delay, cache))
            seconds.append(row)

        single = dict(end=student.frame, outcome=reason) if reason else follow_student(base, student, try_second)
        first.update(single, position=right.position.tolist(), seconds=seconds)

    natural = follow_student(old, new, try_first)
    if natural != {k:case['student'][k] for k in natural}:
        raise ValueError('Uncorrected endpoint changed')
    for actual, ref in zip(firsts, case['trials'], strict=True):
        if {k:actual[k] for k in ref} != ref:
            raise ValueError('Single-correction control differs')
    pairs = [(a,b) for a in firsts for b in a.get('seconds', []) if 'end' in b]
    wins = [(a,b) for a,b in pairs if b['outcome'] == 'trace_end']
    best = max((b['end'] for _,b in pairs), default=None)
    checks = wins or [(a,b) for a,b in pairs if b['end'] == best][:1]
    for first, second in checks:
        if replay_pair(anchor, models['student'], delay, [first,second]) != {k:second[k] for k in natural}:
            raise ValueError('Independent pair replay differs')
    return dict(source=case['source'], episode=ep.number, fingerprint=fingerprint(ep), start=case['start'],
                delay=delay, natural=natural, baseline=case['baseline'], firsts=firsts, tested=len(pairs),
                wins=len(wins), best=best, checked_pairs=[[a['frame'],b['frame']] for a,b in checks])


def main():
    torch.set_num_threads(1)
    output = OUT/'regression-two-corrections.json'
    if output.exists():
        raise ValueError('Output exists')
    checked_plan()
    archive = OUT/'regression-student-path.json'
    single = read(archive)
    frozen = read(OUT/'frozen.json')
    if (single['frozen'] != digest(OUT/'frozen.json') or frozen['plan'] != digest(OUT/'plan.json')
            or single['first_handoffs'] != digest(OUT/'regression-handoffs.json')):
        raise ValueError('Frozen inputs changed')
    fold = frozen['folds']['pooled']
    item = fold['models']['equivalent']
    if item['sha256'] != digest(OUT/item['path']):
        raise ValueError('Student changed')
    models = dict(baseline=parent(), student=parent())
    models['student'].load_state_dict(torch.load(OUT/item['path'], weights_only=True))
    worker, plan = load_worker(), read(EXPANSION/'plan.json')
    results, controls = [], []
    for name, source in plan['sources'].items():
        capture = Path(source['path'])
        if digest(capture) != source['sha256'] or digest(OUT/f'replay-{name}.json') != single['replays'][name]:
            raise ValueError('Capture or archived replay changed')
        for ep in load_capture(capture, plan['worker']):
            for case in (c for c in single['cases'] if c['source'] == name and c['episode'] == ep.number):
                if fingerprint(ep) != case['fingerprint'] or fingerprint(ep) in fold['training_groups']:
                    raise ValueError('Episode or training fold differs')
                if any(t.get('outcome') == 'trace_end' for t in case['trials']):
                    control_case = {k:case[k] for k in ('source','episode','start','delay','baseline','student')}
                    check = student_path(ep, worker, control_case, models)
                    if check['trials'] != case['trials']:
                        raise ValueError('Positive control changed')
                    controls.append(dict(source=name, episode=ep.number, trials=check['trials']))
                else:
                    result = paired_trials(ep, worker, case, models)
                    results.append(result)
                    print(name, ep.number, result['tested'], result['wins'], result['best'], flush=True)
    if (len(results), len(controls)) != (2,1):
        raise ValueError('Incomplete cohort')
    save(output, dict(single=digest(archive), frozen=single['frozen'], positive_controls=controls, cases=results))


if __name__ == '__main__':
    main()
