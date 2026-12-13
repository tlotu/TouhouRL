"""Cross-check paired continuation labels with an episode-held-out linear probe."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from scripts.label_fixed_pair_delays import (
    LabelAudit, MOTION, OUT, REFERENCE, anchor_at, digest, fingerprint, load_capture, load_nets,
    load_worker, prepare, read, save,
)


def inputs(features, idle, right):
    return [float(features[3][2])-float(features[0][2]), right[0]-idle[0], right[1]-idle[1]]


def fit_fold(x, y, groups, test):
    train = ~test
    counts = Counter(groups[train])
    w = np.array([1/counts[g] for g in groups[train]])
    w /= w.sum()
    mean = w @ x[train]
    scale = np.sqrt(w @ ((x[train]-mean)**2))
    scale = np.where(scale > 1e-8, scale, 1.0)
    z = (x-mean)/scale
    target = w @ y[train]
    a = z[train].T*w
    coef = np.linalg.solve(a @ z[train] + np.eye(x.shape[1]), a @ (y[train]-target))
    coef /= scale[:,None]
    return coef, target - mean @ coef


def choose(scores, original):
    if min(scores) > 0:
        return 3
    if max(scores) < 0:
        return 0
    return original


class ProbeOrder(LabelAudit):
    def _select(self, geometry, details):
        original = super()._select(geometry, details)
        if set(geometry) == {0, 3}:
            x = inputs(self.student_input, geometry[0], geometry[3])
            action = choose(x @ self.coef + self.intercept, original)
            details.update(proposed=action, changed=action != original)
        return details['proposed']


def rollouts(records, models):
    worker, parent = load_worker(), load_nets()['parent']
    worker_hash = read(MOTION/'frozen.json')['worker']
    by_id = {e['fingerprint']:e for e in records}
    paths = []
    for source, checksum in read(REFERENCE)['sources'].items():
        if digest(Path(source)) != checksum:
            raise ValueError('Capture changed')
        for ep in load_capture(Path(source), worker_hash, cached_shadow=True):
            key = fingerprint(ep)
            if key not in by_id:
                continue
            coef, intercept = models[key]
            cls = type('HeldOutProbe', (ProbeOrder,), dict(coef=coef, intercept=intercept))
            for c in by_id[key]['paths']:
                env = prepare(anchor_at(ep, worker, c), parent, None, c['delay'], env_class=cls)
                while True:
                    _, _, done, _, info = env.step(0)
                    if done:
                        break
                changes = [d['frame'] for d in env.audit if d.get('changed')]
                if any(d['checked'] > 20 or len(d['shortlist']) > 2 for d in env.audit):
                    raise ValueError('Probe exceeded the search budget')
                if not changes and (env.frame, info['outcome']) != (c['end'], c['outcome']):
                    raise ValueError('Different endpoint without an intervention')
                paths.append(dict(group=key, episode=ep.number, source=source, start=c['start'], delay=c['delay'],
                                  original_end=c['end'], original_outcome=c['outcome'], end=env.frame,
                                  outcome=info['outcome'], changes=changes))
    if len(paths) != sum(len(e['paths']) for e in records):
        raise ValueError('Incomplete held-out replay')
    return paths


def main():
    torch.set_num_threads(1)
    episodes, sources = [], {}
    for name in ('cache', 'switch-guard'):
        path = OUT/f'paired-labels-{name}.json'
        data = read(path)
        if data['reference'] != digest(REFERENCE):
            raise ValueError('Unexpected training reference')
        sources[name] = digest(path)
        episodes.extend(data['episodes'])
    if sorted(e['fingerprint'] for e in episodes) != sorted(read(REFERENCE)['episodes']):
        raise ValueError('Training episodes differ')
    rows = [(e['fingerprint'], i, r) for e in episodes for i,r in enumerate(e['roots'])]
    groups = np.array([g for g, _, _ in rows])
    x = np.array([inputs(r['features'], r['geometry']['0'], r['geometry']['3']) for _, _, r in rows])
    y = np.sign([r['right_minus_idle'] for _, _, r in rows])
    folds = []
    models = {}
    labels = Counter()
    for group in (e['fingerprint'] for e in episodes):
        test = groups == group
        coef, intercept = models[group] = fit_fold(x, y, groups, test)
        predictions = x[test] @ coef + intercept
        for idx, scores in zip(np.flatnonzero(test), predictions, strict=True):
            _, i, root = rows[idx]
            signs = y[idx]
            if (signs == 0).all():
                label = 'tie'
            elif min(signs) < 0 < max(signs):
                label = 'opposite'
            else:
                label = 'right' if max(signs) > 0 else 'idle'
            labels[label] += 1
            action = choose(scores, root['parent'])
            gains, completions = [], []
            for arms in root['trials']:
                other = arms['right' if action == 3 else 'idle']
                base = arms['right' if root['parent'] == 3 else 'idle']
                gains.append(other['end']-base['end'])
                completions.append(int(other['outcome']=='trace_end')-int(base['outcome']=='trace_end'))
            folds.append(dict(group=group, root=i, label=label, scores=scores.tolist(), parent=root['parent'],
                              probe=action, gains=gains, completions=completions))
    paths = rollouts(episodes, models)
    save(OUT/'paired-label-check.json', dict(sources=sources, labels=labels, folds=folds, paths=paths,
         inputs=['right_minus_idle_prior','right_minus_idle_gap','right_minus_idle_ttc'],
         protocol='leave one episode out; equal episode weight; sign of each delay gain; unit ridge; switch on agreement'))
    print(labels, 'frame deltas', np.sum([v['gains'] for v in folds],axis=0))


if __name__ == '__main__':
    main()
