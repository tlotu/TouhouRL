"""Fit a shared right/idle encoder with one or two stage-specific readouts."""
import argparse
from collections import Counter
from copy import deepcopy

import numpy as np
import torch
from torch import nn

from scripts.balance_pair_supervision import GROUPS, balanced_fit, balanced_inputs, replay_episodes
from scripts.check_fixed_pair_labels import choose
from scripts.collect_pair_context import ContextOrder
from scripts.distill_context_changes import preference
from scripts.distill_pair_stage import PLAN, TARGETS
from scripts.label_fixed_pair_delays import OUT, digest, load_nets, load_worker, read, save
from scripts.validate_pair_context import replay


REFERENCE = OUT/'stage-summary.json'
FROZEN = OUT/'heads-frozen.json'
CONFIG = dict(width=8, seed=0, steps=120, learning_rate=0.01, penalty=0.02)
ARMS = ('single', 'heads')


class PairSelector(nn.Module):
    def __init__(self, inputs, count):
        super().__init__()
        self.encoder = nn.Linear(inputs, CONFIG['width'])
        first = nn.Linear(CONFIG['width'], 2)
        self.heads = nn.ModuleList([deepcopy(first) for _ in range(count)])

    def forward(self, x, stage):
        encoded = torch.tanh(self.encoder(x))
        if len(self.heads) == 1:
            return self.heads[0](encoded)
        scores = encoded.new_empty((len(x), 2))
        for idx, head in enumerate(self.heads):
            mask = stage == idx
            scores[mask] = head(encoded[mask])
        return scores


def fit(x, y, groups, stage, count):
    mean, scale, weights, _ = balanced_inputs(x, y, groups)
    torch.manual_seed(CONFIG['seed'])
    model = PairSelector(x.shape[1], count).double()
    features = torch.from_numpy((x-mean)/scale)
    targets = torch.tensor(y, dtype=torch.float64)
    importance = torch.from_numpy(weights)
    indices = torch.from_numpy(stage)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    for _ in range(CONFIG['steps']):
        optimizer.zero_grad()
        error = model(features, indices) - targets
        penalty = model.encoder.weight.square().sum()
        penalty += sum(h.weight.square().sum() for h in model.heads) / count
        loss = (importance * error.square()).sum() + CONFIG['penalty'] * penalty
        loss.backward()
        optimizer.step()
    # Fold the training normalization into the shared projection for replay.
    projection = model.encoder.weight.detach().numpy().T / scale[:, None]
    offset = model.encoder.bias.detach().numpy() - mean @ projection
    heads = [dict(coef=h.weight.detach().numpy().T.tolist(), intercept=h.bias.detach().tolist())
             for h in model.heads]
    encoded = np.tanh(x @ projection + offset)
    scores = np.array([z @ np.array(heads[i % count]['coef']) + heads[i % count]['intercept']
                       for z,i in zip(encoded,stage,strict=True)])
    np.testing.assert_allclose(scores, model(features, indices).detach().numpy(), atol=1e-10, rtol=0)
    return dict(projection=projection.tolist(), offset=offset.tolist(), heads=heads)


def fit_all(x, y, groups, stage):
    return dict(labels=balanced_fit(x, y, groups),
                staged=balanced_fit(np.column_stack((x,1-stage)), y, groups),
                single=fit(x, y, groups, stage, 1), heads=fit(x, y, groups, stage, 2))


def predict(model, x, stage):
    if 'heads' in model:
        x = np.tanh(x @ np.array(model['projection']) + model['offset'])
        model = model['heads'][stage % len(model['heads'])]
    elif len(model['coef']) == len(x)+1:
        x = np.append(x, 1-stage)
    return x @ np.array(model['coef']) + model['intercept']


def freeze():
    plan, data = read(PLAN), read(TARGETS)
    if digest(TARGETS) != plan['targets'] or read(REFERENCE)['frozen'] != digest(PLAN):
        raise ValueError('Stage labels or reference changed')
    roots = {}
    for name, expected in data['labels'].items():
        path = OUT/f'trigger-labels-{name}.json'
        if digest(path) != expected:
            raise ValueError('Changed action archive')
        for group, records in read(path)['episodes'].items():
            for i, root in enumerate(records):
                roots[group,i] = root
    rows = data['targets']
    x = np.array([r['inputs'] for r in rows])
    y = np.array([r['signs'] for r in rows])
    stage = np.array([1-r['remaining_after_hold'] for r in rows])
    groups = np.array([r['group'] for r in rows])
    if Counter(stage.tolist()) != {0:38,1:30} or sorted(set(groups)) != plan['training_groups']:
        raise ValueError('Unexpected training split')
    checks = []
    for key in plan['training_groups']:
        train = groups != key
        models = fit_all(x[train], y[train], groups[train], stage[train])
        for i in np.flatnonzero(~train):
            row = rows[i]
            parent = roots[key,row['index']]['parent']
            values = {name:predict(model,x[i],stage[i]).tolist() for name,model in models.items()}
            actions = {name:choose(scores,parent) for name,scores in values.items()}
            checks.append(dict(group=key, index=row['index'], stage=int(stage[i])+1, parent=parent,
                               label=preference(row['right_minus_idle']), scores=values, **actions))
    students = fit_all(x, y, groups, stage)
    for name in ('labels','staged'):
        for field in ('coef','intercept'):
            np.testing.assert_allclose(students[name][field], plan['students'][name][field], atol=1e-12, rtol=0)
    scores = {}
    for number in (1,2):
        scores[number] = {}
        for label, target in [('idle',0), ('right',3)]:
            subset = [c for c in checks if c['stage']==number and c['label']==label]
            scores[number][label] = dict(total=len(subset), **{k:sum(c[k]==target for c in subset)
                                                              for k in ('parent',*students)})
    save(FROZEN, dict(config=CONFIG, previous=digest(REFERENCE), targets=digest(TARGETS), external=plan['external'],
                      models=plan['models'], students={k:students[k] for k in ARMS}, limit=plan['limit'],
                      checks=checks, correct=scores))
    print(scores)


class SharedOrder(ContextOrder):
    stage = 0

    def _probe_scores(self, x):
        hidden = np.tanh(x @ self.projection + self.offset)
        return hidden @ self.coef + self.intercept


def selector(model):
    heads = [(np.array(h['coef']), np.array(h['intercept'])) for h in model['heads']]
    return type('FrozenOrder', (SharedOrder,), dict(projection=np.array(model['projection']),
                offset=np.array(model['offset']), heads=heads, coef=heads[0][0], intercept=heads[0][1]))


def consume(env, change, number):
    if number != env.stage+1:
        raise ValueError('Incorrect intervention stage')
    change['head'] = env.stage if len(env.heads) == 2 else 0
    env.stage += 1
    if number == 1:
        env.coef, env.intercept = env.heads[-1]


def evaluate(name):
    plan = read(FROZEN)
    if digest(REFERENCE) != plan['previous'] or digest(TARGETS) != plan['targets']:
        raise ValueError('Frozen references differ')
    old = {(r['fingerprint'],r['start'],r['delay']):r for r in read(REFERENCE)['paths']}
    worker, parent = load_worker(), load_nets()['parent']
    classes = {arm:selector(model) for arm,model in plan['students'].items()}
    rows = []
    for ep,key,cases in replay_episodes(name,plan):
        for case in cases:
            ref = old[key,case['start'],case['delay']]
            if ref['parent'] != case['parent']:
                raise ValueError('Parent archive differs')
            row = {k:ref[k] for k in ('fingerprint','source','episode','start','delay','parent','labels','staged')}
            row['changes'] = {}
            for arm,cls in classes.items():
                result = replay(ep, case, worker, parent, cls, plan['limit'], on_change=consume)
                for i,change in enumerate(result['changes']):
                    expected = predict(plan['students'][arm], np.array(change['inputs']), i)
                    np.testing.assert_allclose(expected, change['scores'], atol=1e-10, rtol=0)
                    if change['head'] != (i if arm == 'heads' else 0):
                        raise ValueError('Incorrect output head')
                row[arm] = result['context']
                row['changes'][arm] = result['changes']
            rows.append(row)
        print(name, ep.number, len(rows), flush=True)
    save(OUT/f'heads-{name}.json', dict(frozen=digest(FROZEN),paths=rows))


def isolate_second():
    summary = OUT/'heads-summary.json'
    plan = read(FROZEN)
    paired = read(summary)
    if paired['frozen'] != digest(FROZEN) or plan['limit'] != 2:
        raise ValueError('Unexpected model or intervention budget')
    rows = paired['paths']
    lookup = {(r['fingerprint'], r['start'], r['delay']):r for r in rows}
    worker, parent = load_worker(), load_nets()['parent']
    cls = selector(plan['students']['heads'])
    for name in GROUPS:
        for ep,key,cases in replay_episodes(name, plan):
            for case in cases:
                row = lookup.pop((key, case['start'], case['delay']))
                result = replay(ep, case, worker, parent, cls, 1, on_change=consume)
                changes = row['changes']['heads']
                if result['changes'] != changes[:1]:
                    raise ValueError('First intervention differs')
                row['first'] = result['context']
                if len(changes) < 2 and row['first'] != row['heads']:
                    raise ValueError('Unchanged path differs')
        print(name, len(lookup), 'remaining', flush=True)
    if lookup:
        raise ValueError('Missing paths')

    def contrast(paths):
        result = {}
        for base, arm in [('parent','first'), ('first','heads')]:
            delta = [int(r[arm]['outcome']=='trace_end')-int(r[base]['outcome']=='trace_end') for r in paths]
            result[arm] = dict(base=base, complete=sum(r[arm]['outcome']=='trace_end' for r in paths),
                               frames=sum(r[arm]['frames'] for r in paths), rescued=delta.count(1),
                               lost=delta.count(-1), gain=sum(r[arm]['frames']-r[base]['frames'] for r in paths))
        return result

    save(OUT/'heads-first-only.json', dict(reference=digest(summary), all_paths=contrast(rows),
         by_delay=[contrast([r for r in rows if r['delay']==d]) for d in (0,1)], paths=rows))
    print(contrast(rows))


def totals(rows):
    result = {}
    for arm in ('parent','labels','staged',*ARMS):
        delta = [int(r[arm]['outcome']=='trace_end')-int(r['parent']['outcome']=='trace_end') for r in rows]
        result[arm] = dict(complete=sum(r[arm]['outcome']=='trace_end' for r in rows),
                           frames=sum(r[arm]['frames'] for r in rows), rescued=delta.count(1), lost=delta.count(-1))
    return result


def report():
    rows, groups = [], {}
    for name in GROUPS:
        shard = read(OUT/f'heads-{name}.json')
        if shard['frozen'] != digest(FROZEN):
            raise ValueError('Mixed model versions')
        groups[name] = totals(shard['paths'])
        rows.extend(shard['paths'])
    expected = {(r['fingerprint'],r['start'],r['delay']) for r in read(REFERENCE)['paths']}
    if len(rows) != 56 or {(r['fingerprint'],r['start'],r['delay']) for r in rows} != expected:
        raise ValueError('Incomplete comparison')
    save(OUT/'heads-summary.json', dict(frozen=digest(FROZEN), all_paths=totals(rows), by_group=groups,
         by_delay=[totals([r for r in rows if r['delay']==d]) for d in (0,1)], paths=rows))
    print(totals(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', *GROUPS, 'report', 'first-only'])
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    if stage == 'freeze':
        freeze()
    elif stage == 'report':
        report()
    elif stage == 'first-only':
        isolate_second()
    else:
        evaluate(stage)
