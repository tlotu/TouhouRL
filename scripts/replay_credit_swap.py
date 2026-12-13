"""Test one prior direction-3 override at the first future idle disagreement."""
import argparse
from pathlib import Path

import torch

from scripts.audit_departure_handoffs import start_forced_hold
from scripts.audit_sequence_pilot_handoffs import advance, finish, match_state, prepare, selected
from scripts.distill_correction_credit import (
    DEST, EXPANSION, LIVE, TeacherAudit, anchor_at, digest, fingerprint, load_capture, load_models,
    load_worker, prior_model, read, save,
)


def trial(anchor, models, case):
    delay = case['delay']
    old, new = [prepare(anchor, m, None, delay, env_class=TeacherAudit) for m in models]
    first = None
    while True:
        match_state(old, new)
        a, b = selected(old), selected(new)
        if (a,b) == (3,0):
            first = new.frame
            new = start_forced_hold(new, a, delay)
            reason = advance(new, a)
            if reason is None:
                result = finish(new)
                return dict(trigger=first, end=result['end'], outcome=result['outcome'])
            break
        if b is None:
            _, _, done, _, info = new.step(0)
            if not done:
                raise ValueError('Expected terminal student')
            reason = info['outcome']
            break
        if a != b:
            old = start_forced_hold(old, b, delay)
        reason = advance(new, b)
        if advance(old, b) != reason:
            raise ValueError('Matched holds differ')
        if reason:
            break
    if first is None and (new.frame,reason) != (case['future']['end'],case['future']['outcome']):
        raise ValueError('Unmodified control differs')
    return dict(trigger=first, end=new.frame, outcome=reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=['leaf','reuse','held'])
    name = parser.parse_args().source
    torch.set_num_threads(1)
    frozen = read(DEST/'frozen.json')
    expansion = read(EXPANSION/'plan.json')
    archive = DEST/f'eval-{name}.json'
    data = read(archive)
    if data['frozen'] != digest(DEST/'frozen.json'):
        raise ValueError('Archive differs')
    path = LIVE if name == 'held' else Path(expansion['sources'][name]['path'])
    checksum = (read(DEST/'plan.json')['files'][str(LIVE)] if name == 'held'
                else expansion['sources'][name]['sha256'])
    if digest(path) != checksum:
        raise ValueError('Capture differs')
    kwargs = dict(budget_student=load_models()[1]['motion']) if name == 'held' else {}
    worker, rows = load_worker(), []
    for ep in load_capture(path, expansion['worker'], **kwargs):
        h = fingerprint(ep)
        cases = [c for c in data['paths'] if c['fingerprint'] == h and c['cohort'] != 'previous_demo_episodes']
        if not cases:
            continue
        fold = frozen['folds'].get(h, frozen['folds']['pooled'])
        item = fold['models']['future']
        if digest(DEST/item['path']) != item['sha256'] or h in fold['training']:
            raise ValueError('Held model differs')
        models = [prior_model(fold['initial']) for _ in range(2)]
        models[1].load_state_dict(torch.load(DEST/item['path'], weights_only=True))
        for c in cases:
            result = trial(anchor_at(ep, worker, c), models, c)
            rows.append(dict(source=name, episode=ep.number, fingerprint=h, start=c['start'], delay=c['delay'],
                             future=c['future'], cohort=c['cohort'], **result))
    if len(rows) != sum(r['cohort'] != 'previous_demo_episodes' for r in data['paths']):
        raise ValueError('Incomplete comparison')
    save(DEST/f'one-swap-{name}.json', dict(archive=digest(archive), rule='once: prior 3 and future 0', paths=rows))


if __name__ == '__main__':
    main()
