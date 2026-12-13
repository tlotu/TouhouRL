"""Replay a frozen right/idle gate on archived episodes and time matched searches."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts.audit_sequence_pilot_handoffs import match_state, prepare, selected
from scripts.compare_verified_order import (
    MOTION, PRIOR_SHADOW, GeometryOrder, load_capture, load_models, summarize,
)
from scripts.distill_right_idle_scores import (
    OUT, anchor_at, digest, fingerprint, load_nets, load_worker, read, save,
)
from scripts.replay_fixed_pair_support import FixedScores, SupportedOrder


def result(env, info):
    return summarize(dict(start=env.start, end=env.frame, outcome=info['outcome'], decisions=env.audit))


def changes(env):
    return [dict(frame=d['frame'], original=d['original'], alternative=d['alternative'],
                 margin=d['margin'], accepted=d['accepted']) for d in env.audit if 'accepted' in d]


def compare(anchor, delay, nets, index):
    specs = [(nets['parent'], GeometryOrder), (nets['gate'], SupportedOrder)]
    envs = [None, None]
    order = (0, 1) if index % 2 == 0 else (1, 0)
    for i in order:
        envs[i] = prepare(anchor, specs[i][0], None, delay, env_class=specs[i][1])
    parent, gate = envs
    timings = []
    different = False
    while True:
        match_state(parent, gate)
        left, right = (env.audit[-1] for env in envs)
        if any(left.get(k) != right.get(k) for k in ('frame', 'shortlist', 'geometry', 'checked')):
            raise ValueError('Same-state candidate pair or verification differs')
        if len(left['shortlist']) > 2 or left['checked'] > 20:
            raise ValueError('Budget exceeded')
        flip = selected(parent) != selected(gate)
        if flip != right.get('accepted', False):
            raise ValueError('Gate decision differs from executed choice')
        different |= flip
        timings.append([parent.frame, left['checked'], left['ms'], right['ms']])
        # Follow the parent after measuring both decisions on identical inputs.
        gate.choices = parent.choices
        order = order[::-1]
        step = [None, None]
        for i in order:
            step[i] = envs[i].step(0)
        if step[0][2:4] != step[1][2:4]:
            raise ValueError('Common action terminated differently')
        if step[0][2]:
            if step[0][4]['outcome'] != step[1][4]['outcome'] or parent.frame != gate.frame:
                raise ValueError('Common path endpoint differs')
            break
    baseline = result(parent, step[0][4])
    gate_info = step[1][4]
    if different:
        gate = prepare(anchor, nets['gate'], None, delay, env_class=SupportedOrder)
        while True:
            _, _, done, _, gate_info = gate.step(0)
            if done:
                break
    return dict(parent=baseline, gate=result(gate, gate_info), changes=changes(gate), timing=timings)


def main():
    torch.set_num_threads(1)
    nets = load_nets()
    nets['gate'] = FixedScores(nets['preserved']).eval()
    motion = read(MOTION/'frozen.json')
    seen = set(motion['train_hashes'])
    for stage in ('reuse', 'held'):
        seen.update(c['group'] for c in read(OUT/f'{stage}.json')['paths'])
    hashes = load_models()[1]
    worker = load_worker()
    references = {g: Path(f'runs/hrl-young-verified-order-{g}-001.json')
                  for g in ('fresh', 'archive', 'development')}
    manifest = dict(checkpoint=digest(OUT/'student.pt'), gate_source=digest(Path('scripts/replay_fixed_pair_support.py')),
                    threshold=SupportedOrder.threshold, references={g:digest(p) for g,p in references.items()})
    if manifest['threshold'] != 1.0 or SupportedOrder.use_ttc or SupportedOrder.lock:
        raise ValueError('Unexpected gate configuration')
    rows = []
    for group, path in references.items():
        report = read(path)
        if seen.intersection(report['episodes']):
            raise ValueError('Evaluation overlaps training or prior comparison')
        seen.update(report['episodes'])
        ids = []
        before = len(rows)
        for source, checksum in report['sources'].items():
            capture = Path(source)
            if digest(capture) != checksum:
                raise ValueError('Capture changed')
            options = {}
            if group == 'development':
                options['cached_shadow'] = True
            elif group == 'fresh' or capture == PRIOR_SHADOW:
                options['budget_student'] = hashes['motion' if group == 'fresh' else 'original']
            for ep in load_capture(capture, motion['worker'], **options):
                key = fingerprint(ep)
                if key not in report['episodes']:
                    continue
                ids.append(key)
                for c in report['cases']:
                    if (c['source'], c['episode']) != (source, ep.number):
                        continue
                    row = compare(anchor_at(ep, worker, c), c['delay'], nets, len(rows))
                    rows.append(dict(group=group, fingerprint=key, source=source, episode=ep.number,
                                     start=c['start'], delay=c['delay'], **row))
                print(group, ep.number, len(rows), flush=True)
        if sorted(ids) != sorted(report['episodes']) or len(rows)-before != len(report['cases']):
            raise ValueError('Incomplete reference group')
    times = np.array([v for r in rows for v in r['timing']])
    latency = {k:dict(zip(('p50','p95','p99'), np.percentile(times[:,i], [50,95,99])))
               for k,i in [('parent',2),('gate',3)]}
    counts = Counter(np.sign(r['gate']['frames'] - r['parent']['frames']).item() for r in rows)
    print(len(rows), counts, len(times), latency, flush=True)
    save(OUT/'external-support.json', dict(**manifest, timing_columns=['frame','checked','parent_ms','gate_ms'],
                                           latency_ms=latency, paths=rows))


if __name__ == '__main__':
    main()
