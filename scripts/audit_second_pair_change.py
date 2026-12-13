"""Compare the parent's action and one more intervention at the second disagreement."""
from pathlib import Path

import torch

from scripts.audit_first_pair_change import common, restore_models
from scripts.audit_sequence_pilot_handoffs import advance, finish, selected
from scripts.audit_training_escape import fork_env
from scripts.check_fixed_pair_labels import inputs
from scripts.compare_verified_order import safer_choice, summarize
from scripts.label_fixed_pair_delays import (
    LabelAudit, MOTION, OUT, REFERENCE, anchor_at, digest, fingerprint, load_capture,
    load_nets, load_worker, prepare, read, save,
)


def endpoint(result):
    return {k: result[k] for k in ('end', 'outcome')}


def step(env):
    frame, action = env.frame, selected(env)
    _, _, done, _, info = env.step(0)
    if action is not None and (env.history[-1]['frame'], env.history[-1]['request']) != (frame, action):
        raise ValueError('Verified action was not executed')
    if done:
        return endpoint(summarize(dict(start=env.start, end=env.frame, outcome=info['outcome'], decisions=env.audit)))


def replay(ep, worker, model, cls, case, archived):
    env = prepare(anchor_at(ep, worker, case), model, None, case['delay'], env_class=cls)
    once = None
    first = second = None
    while True:
        if once is not None:
            common(once, env)
        d = env.audit[-1]
        if d.get('changed'):
            frame = env.frame
            original, action = safer_choice(d['geometry']), selected(env)
            if {original, action} != {0, 3}:
                raise ValueError('Invalid disagreement')
            if first is None:
                first = dict(frame=frame, parent=original, probe=action)
                # Both arms execute the first intervention. Only the selector for
                # subsequent decisions differs between the two copies.
                once = fork_env(env)
                once.__class__ = LabelAudit
            else:
                if selected(once) != original:
                    raise ValueError('Parent action differs on the matched state')
                x = inputs(env.student_input, d['geometry'][0], d['geometry'][3])
                second = dict(frame=frame, parent=original, probe=action, geometry=d['geometry'],
                              position=env.position.tolist(), inputs=x, scores=(x @ cls.coef + cls.intercept).tolist())
                env.__class__ = LabelAudit
                break
        if once is not None and selected(once) != selected(env):
            raise ValueError('Unexpected divergence before the second change')
        result = step(env)
        if once is not None and step(once) != result:
            raise ValueError('Matched prefix ended differently')
        if result is not None:
            one_result = two_result = result
            break

    if second is not None:
        results = []
        for arm, action in [(once, second['parent']), (env, second['probe'])]:
            reason = advance(arm, action)
            if reason:
                result = summarize(dict(start=arm.start, end=arm.frame, outcome=reason, decisions=arm.audit))
            else:
                result = finish(arm)
            results.append(endpoint(result))
        one_result, two_result = results
    actual = [d['frame'] for d in env.audit if d.get('changed')]
    if (actual != case['changes'][:2] or first != archived['first'] or one_result != archived['once']
            or (len(case['changes']) <= 2 and two_result != archived['repeated'])):
        raise ValueError('Changed prefix or reference outcome differs')
    return dict(**archived, second=second, twice=two_result, twice_decisions=len(env.audit))


def main():
    torch.set_num_threads(1)
    previous, original = OUT/'first-change-all.json', OUT/'paired-label-check.json'
    archive, report = read(previous), read(original)
    if archive['reference'] != digest(original):
        raise ValueError('One-change archive references a different policy')
    once = {(c['group'], c['start'], c['delay']): c for c in archive['paths']}
    cases = report['paths']
    models = restore_models(report, {c['group'] for c in cases})
    model, worker = load_nets()['parent'], load_worker()
    worker_hash = read(MOTION/'frozen.json')['worker']
    rows = []
    for source, checksum in read(REFERENCE)['sources'].items():
        path = Path(source)
        if digest(path) != checksum:
            raise ValueError('Capture changed')
        for ep in load_capture(path, worker_hash, cached_shadow=True):
            key = fingerprint(ep)
            for c in (c for c in cases if c['source'] == source and c['episode'] == ep.number):
                if c['group'] != key:
                    raise ValueError('Episode differs')
                rows.append(replay(ep, worker, model, models[key], c, once[key,c['start'],c['delay']]))
            if key in models:
                print(path.stem, ep.number, len(rows), flush=True)
    if len(rows) != 56 or {(c['group'], c['start'], c['delay']) for c in rows} != once.keys():
        raise ValueError('Incomplete replay cohort')
    save(OUT/'second-change-all.json', dict(reference=digest(original), once=digest(previous), paths=rows))


if __name__ == '__main__':
    main()
