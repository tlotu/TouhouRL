"""Add unique change-site labels to the frozen window dataset and compare rollouts."""
import argparse
from collections import Counter

import numpy as np
import torch

from scripts.balance_pair_supervision import GROUPS, SOURCES, balanced_fit
from scripts.check_fixed_pair_labels import choose
from scripts.label_context_changes import ARCHIVE, BASE
from scripts.label_fixed_pair_delays import OUT, digest, read, save
from scripts.validate_pair_context import evaluate, training_arrays


FROZEN = OUT/'trigger-frozen.json'


def distribution(records):
    x = np.array([r['inputs'] for r in records])
    return dict(count=len(records), episodes=len({r['group'] for r in records}),
                parent_idle=sum(r['original']==0 for r in records),
                applied_idle=int((x[:,3]==1).sum()), previous_both=int((x[:,22]*x[:,29]).sum()),
                median_frame=float(np.median([r['frame'] for r in records])),
                median_absolute_prior_gap_ttc=np.median(np.abs(x[:,:3]), axis=0).tolist())


def profile():
    archive = read(ARCHIVE)
    plan = read(BASE)
    samples = []
    for name in SOURCES:
        path = OUT/f'context-inputs-{name}.json'
        data = read(path)
        labels = OUT/f'paired-labels-{name}.json'
        if digest(path) != plan['sources'][name] or data['labels'] != digest(labels):
            raise ValueError('Window features changed')
        for ep in read(labels)['episodes']:
            key = ep['fingerprint']
            for root, x in zip(ep['roots'], data['features'][key], strict=True):
                samples.append(dict(group=key, frame=root['frame'], original=root['parent'], inputs=x))
    result = dict(window=distribution(samples))
    for cohort in ('training','external'):
        rows = [dict(group=c['fingerprint'], **v) for c in archive[cohort]['paths'] for v in c['changes']]
        result[cohort] = distribution(rows)
    return result


def preference(gains):
    if not any(gains):
        return 'tie'
    if min(gains) < 0 < max(gains):
        return 'opposite'
    return 'right' if max(gains) > 0 else 'idle'


def freeze():
    plan = read(BASE)
    old, windows, groups, x, y, sources = training_arrays()
    if plan['sources'] != sources or read(ARCHIVE)['frozen'] != digest(BASE):
        raise ValueError('Window model differs')
    roots, shards = [], {}
    for name in SOURCES:
        path = OUT/f'trigger-labels-{name}.json'
        data = read(path)
        if data['archive'] != digest(ARCHIVE):
            raise ValueError('Trigger archive differs')
        shards[name] = digest(path)
        for group, records in data['episodes'].items():
            roots.extend((group,r) for r in records)
    added = [(g,r) for g,r in roots if r['window_index'] is None]
    if not set(g for g,r in roots) <= set(groups) or sum(len(r['visits']) for g,r in roots) != 72:
        raise ValueError('Unexpected trigger cohort')
    features = np.vstack((x, [r['inputs'] for g,r in added]))
    targets = np.vstack((y, np.sign([r['right_minus_idle'] for g,r in added])))
    ids = np.concatenate((groups, [g for g,r in added]))
    models, checks = {}, []
    for key in plan['models']:
        train = ids != key
        model = models[key] = balanced_fit(features[train], targets[train], ids[train])
        for i in np.flatnonzero(~train):
            if i < len(windows):
                ref = windows[i][0]
                parent, label, source = ref['parent'], ref['label'], 'window'
            else:
                root = added[i-len(windows)][1]
                parent, label, source = root['parent'], preference(root['right_minus_idle']), 'added'
            predictions = {}
            for tag, m in [('before',plan['models'][key]), ('after',model)]:
                scores = features[i] @ np.array(m['coef']) + m['intercept']
                predictions[tag] = choose(scores, parent)
            checks.append(dict(group=key, source=source, label=label, parent=parent, **predictions))
    result = dict(training=old['training'], external=old['external'], baseline=plan['baseline'],
                  prior=digest(ARCHIVE), shards=shards, distribution=profile(), models=models,
                  pooled=balanced_fit(features, targets, ids), limit=plan['limit'], checks=checks,
                  unique_triggers=len(roots), added=len(added), training_rows=len(ids),
                  added_labels=Counter(preference(r['right_minus_idle']) for g,r in added))
    save(FROZEN, result)
    print(len(roots), len(added), result['added_labels'])


def totals(rows):
    result = {}
    for arm in ('parent','before','after'):
        completed = [r[arm]['outcome']=='trace_end' for r in rows]
        baseline = [r['parent']['outcome']=='trace_end' for r in rows]
        result[arm] = dict(completed=sum(completed), frames=sum(r[arm]['frames'] for r in rows),
                           rescued=sum(a and not b for a,b in zip(completed,baseline)),
                           lost=sum(b and not a for a,b in zip(completed,baseline)))
    return result


def intervention_effects(plan):
    """Check that each second hold starts with the first hold's parent continuation."""
    effects = [Counter(), Counter()]
    first, second = {}, {}
    for name, checksum in plan['shards'].items():
        path = OUT/f'trigger-labels-{name}.json'
        if digest(path) != checksum:
            raise ValueError('Trigger labels changed')
        for group, records in read(path)['episodes'].items():
            for root in records:
                for visit in root['visits']:
                    key = group, visit['start'], visit['delay']
                    trial = root['trials'][visit['delay']]
                    before = trial['idle' if root['parent']==0 else 'right']
                    after = trial['idle' if root['proposed']==0 else 'right']
                    if visit['number'] == 1:
                        first[key] = after
                    else:
                        second[key] = before
                    counts = effects[visit['number']-1]
                    counts['visits'] += 1
                    counts['frames'] += after['end'] - before['end']
                    counts['rescued'] += int(before['outcome']!='trace_end' and after['outcome']=='trace_end')
                    counts['lost'] += int(before['outcome']=='trace_end' and after['outcome']!='trace_end')
    if any(first[key] != outcome for key, outcome in second.items()):
        raise ValueError('Inconsistent parent continuation between interventions')
    return effects


def report():
    plan = read(FROZEN)
    if plan['prior'] != digest(ARCHIVE):
        raise ValueError('Original rollouts changed')
    archive = read(ARCHIVE)
    results = dict(original_interventions=intervention_effects(plan))
    for cohort, names in [('training', SOURCES), ('external', GROUPS)]:
        old = {(c['fingerprint'],c['start'],c['delay']):c for c in archive[cohort]['paths']}
        rows = []
        for name in names:
            data = read(OUT/f'trigger-eval-{name}.json')
            if data['frozen'] != digest(FROZEN):
                raise ValueError('Mixed probes')
            for r in data['paths']:
                ref = old.pop((r['fingerprint'],r['start'],r['delay']))
                if r['parent'] != ref['parent']:
                    raise ValueError('Parent control differs')
                r['before'] = ref['context']
                r['after'] = r.pop('context')
                r['prior_changes'] = ref['changes']
                rows.append(r)
        if old or len(rows)!=56:
            raise ValueError('Missing reference paths')
        results[cohort] = dict(all_paths=totals(rows), paths=rows,
                               by_delay=[totals([r for r in rows if r['delay']==d]) for d in (0,1)])
        print(cohort, results[cohort]['all_paths'])
    save(OUT/'trigger-summary.json', dict(frozen=digest(FROZEN), **results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', *SOURCES, *GROUPS, 'report'])
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    if stage == 'freeze':
        freeze()
    elif stage == 'report':
        report()
    else:
        evaluate(stage, 'trigger')
