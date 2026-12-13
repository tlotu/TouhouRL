"""Cross the prior and future-credit policies on the opposing delay outcomes."""
from pathlib import Path
import argparse
import hashlib

import torch

from scripts.audit_leaf_regressions import student_path
from scripts.audit_sequence_pilot_handoffs import advance, inspect, match_state, prepare, selected
from scripts.audit_protected_departures import branch
from scripts.distill_leaf_handoffs import anchor_at
from scripts.distill_correction_credit import DEST, EXPANSION, TeacherAudit, digest, fingerprint, load_capture
from scripts.distill_correction_credit import load_worker, prior_model, read, save


def cross_delay(ep, worker, case, models, ref):
    delay = case['delay']
    anchor = anchor_at(ep, worker, case)
    envs = {k:prepare(anchor, model, None, delay, env_class=TeacherAudit) for k,model in models.items()}
    for env in envs.values():
        while env.frame < ref['root']['frame']:
            if advance(env, selected(env)):
                raise ValueError('Common prefix ended early')
    match_state(*envs.values())
    hashes = {hashlib.sha256(e.student_input.tobytes()).hexdigest() for e in envs.values()}
    if len(hashes) != 1:
        raise ValueError('Policy inputs differ')
    arms = []
    for first, origin in envs.items():
        action = selected(origin)
        if action != ref['root'][first]['action'] or action is None:
            raise ValueError('Unexpected intervention')
        for policy, env in envs.items():
            if first == policy:
                control = case[policy]
            elif first == ref['winner']:
                control = ref['prefixes'][0]
            else:
                control = ref['reverse_once']
            for lag in (0,1):
                outcome = branch(env, action, lag, {})
                if lag == delay and outcome != {k:control[k] for k in outcome}:
                    raise ValueError('Native delay control differs')
                arms.append(dict(first=first, action=action, policy=policy, delay=lag, **outcome))
    return dict(origin_delay=delay, root=ref['root'], input_hash=hashes.pop(), arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cross-delay', action='store_true')
    cross = parser.parse_args().cross_delay
    torch.set_num_threads(1)
    handoffs = DEST/'reuse-delay-handoffs.json'
    output = DEST/'reuse-cross-delay.json' if cross else handoffs
    if output.exists():
        raise ValueError('Output exists')
    plan = read(DEST/'plan.json')
    frozen = read(DEST/'frozen.json')
    archive = DEST/'eval-reuse.json'
    ref = read(archive)
    if (ref['frozen'] != digest(DEST/'frozen.json') or frozen['plan'] != digest(DEST/'plan.json')
            or digest(EXPANSION/'plan.json') != plan['files'][str(EXPANSION/'plan.json')]):
        raise ValueError('Frozen cohort changed')
    expansion = read(EXPANSION/'plan.json')
    source = expansion['sources']['reuse']
    path = Path(source['path'])
    if digest(path) != source['sha256']:
        raise ValueError('Capture changed')
    ep, = (e for e in load_capture(path, expansion['worker']) if e.number == 3)
    h = fingerprint(ep)
    fold = frozen['folds'][h]
    item = fold['models']['future']
    if h in fold['training'] or digest(DEST/item['path']) != item['sha256']:
        raise ValueError('Held fold differs')
    old, new = [prior_model(fold['initial']) for _ in range(2)]
    new.load_state_dict(torch.load(DEST/item['path'], weights_only=True))
    models = dict(baseline=old, student=new)
    worker = load_worker()
    results = []
    for delay in (0, 1):
        archived, = (c for c in ref['paths'] if (c['fingerprint'],c['start'],c['delay']) == (h,0,delay))
        case = dict(source='reuse', episode=ep.number, start=0, delay=delay,
                    baseline=archived['prior'], student=archived['future'])
        if sum(case[k]['outcome'] == 'trace_end' for k in models) != 1:
            raise ValueError('Expected opposing outcomes')
        if cross:
            previous = read(handoffs)
            if previous['archive'] != digest(archive):
                raise ValueError('Handoff archive differs')
            row, = (r for r in previous['cases'] if r['delay'] == delay)
            results.append(cross_delay(ep, worker, case, models, row))
            continue
        result = inspect(ep, worker, case, None, models, env_class=TeacherAudit)
        scan = student_path(ep, worker, case, models)
        first = scan['trials'][0]
        ref_once = result['prefixes'][0] if result['winner'] == 'baseline' else result['reverse_once']
        if (first['frame'] != result['root']['frame']
                or any(first[k] != ref_once[k] for k in ('end','outcome'))):
            raise ValueError('First swap differs between replays')
        result['one_prior_hold_on_future_path'] = scan['trials']
        results.append(result)
        print(delay, first['frame'], first['end'], result['reverse_once'], result['prefixes'][-1], flush=True)
    save(output, dict(archive=digest(archive), frozen=ref['frozen'], cases=results))


if __name__ == '__main__':
    main()
