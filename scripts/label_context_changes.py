"""Label actual held-out selector changes with paired frozen-parent continuations."""
import argparse
import json

import numpy as np
import torch

from scripts.audit_departure_stop_recovery import stop_state
from scripts.audit_protected_departures import branch
from scripts.audit_training_escape import fork_env
from scripts.balance_pair_supervision import SOURCES, replay_episodes
from scripts.collect_pair_context import ContextOrder
from scripts.label_fixed_pair_delays import LabelAudit, OUT, digest, load_nets, load_worker, read, save
from scripts.validate_pair_context import replay


BASE = OUT/'context-frozen.json'
ARCHIVE = OUT/'context-summary.json'


def identity(root, features):
    fields = ('frame', 'position', 'buffer', 'belief', 'previous_features_sha256', 'ranking')
    return json.dumps([*[root[k] for k in fields], features], sort_keys=True)


def endpoint(row):
    return {k:row[k] for k in ('end','outcome')}


def collect(ep, cases, model, worker, parent, old, features, controls):
    cls = type('TriggerProbe', (ContextOrder,), dict(coef=np.array(model['coef']),
                                                   intercept=np.array(model['intercept'])))
    prior = {identity(root, x):i for i,(root,x) in enumerate(zip(old['roots'], features, strict=True))}
    roots, indices, cache = [], {}, {}
    for case in cases:
        ref = controls[case['start'],case['delay']]
        if not ref['changes']:
            continue

        def label(env, change, number):
            if change != ref['changes'][number-1]:
                raise ValueError('Trigger inputs or prediction differ')
            state = dict(frame=env.frame, position=env.position.tolist(), **stop_state(env))
            key = identity(state, change['inputs'])
            if key not in indices:
                # Keep the history and input queue, but disable every later intervention.
                root = fork_env(env)
                root.__class__ = LabelAudit
                trials = [{name:branch(root, action, delay, cache) for name, action in [('idle',0),('right',3)]}
                          for delay in (0,1)]
                idx = prior.get(key)
                if idx is not None and old['roots'][idx]['trials'] != trials:
                    raise ValueError('Window and trigger labels disagree')
                gains = [t['right']['end']-t['idle']['end'] for t in trials]
                indices[key] = len(roots)
                roots.append(dict(**state, inputs=change['inputs'], parent=change['original'],
                                  proposed=change['action'], window_index=idx, trials=trials,
                                  right_minus_idle=gains, visits=[]))
            record = roots[indices[key]]
            if (record['parent'],record['proposed']) != (change['original'],change['action']):
                raise ValueError('Duplicate trigger has different actions')
            arms = record['trials'][case['delay']]
            base = 'idle' if record['parent'] == 0 else 'right'
            alt = 'right' if base == 'idle' else 'idle'
            if number == 1 and arms[base] != endpoint(ref['parent']):
                raise ValueError('Natural parent path differs')
            if number == len(ref['changes']) and arms[alt] != endpoint(ref['context']):
                raise ValueError('Final intervention continuation differs')
            record['visits'].append(dict(start=case['start'], delay=case['delay'], number=number))

        result = replay(ep, case, worker, parent, cls, 2, on_change=label)
        if result['changes'] != ref['changes'] or result['context'] != ref['context']:
            raise ValueError('Trigger rollout changed')
    return roots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=SOURCES)
    name = parser.parse_args().source
    torch.set_num_threads(1)
    plan, archive = read(BASE), read(ARCHIVE)
    inputs_path = OUT/f'context-inputs-{name}.json'
    labels_path = OUT/f'paired-labels-{name}.json'
    inputs = read(inputs_path)
    if (archive['frozen'] != digest(BASE) or digest(inputs_path) != plan['sources'][name]
            or digest(labels_path) != inputs['labels']):
        raise ValueError('Label source changed')
    labels = {ep['fingerprint']:ep for ep in read(labels_path)['episodes']}
    worker, parent = load_worker(), load_nets()['parent']
    episodes = {}
    for ep, key, cases in replay_episodes(name, plan):
        controls = {(c['start'],c['delay']):c for c in archive['training']['paths'] if c['fingerprint']==key}
        roots = collect(ep, cases, plan['models'][key], worker, parent, labels[key], inputs['features'][key], controls)
        if sum(len(r['visits']) for r in roots) != sum(len(c['changes']) for c in controls.values()):
            raise ValueError('Incomplete trigger set')
        episodes[key] = roots
        print(name,ep.number,len(roots),flush=True)
    save(OUT/f'trigger-labels-{name}.json', dict(archive=digest(ARCHIVE), episodes=episodes))


if __name__ == '__main__':
    main()
