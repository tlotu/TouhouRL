"""Label geometric departures on-policy and test a two-delay veto with whole-episode exclusion."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np
import torch

from scripts.audit_departure_stop_recovery import RankedDeparture, stop_state
from scripts.audit_protected_departures import RUN, branch
from scripts.audit_sequence_pilot_handoffs import PILOT, prepare, selected
from scripts.collect_idle_departures import FIELDS
from scripts.compare_verified_order import CoverageEnv, GeometryOrder, MOTION, fingerprint, load_capture, load_models, load_worker, summarize
from scripts.distill_protected_sequence import demonstrations, protection, save, train
from scripts.train_idle_departure_gate import GAIN_CAP, RIDGE, fit, predict, weighted_ridge
from scripts.train_replay_hrl import digest
from scripts.audit_departure_handoffs import FROZEN
from scripts.evaluate_idle_departure_gate import CONTEXT_FIELDS, ContextOrder


DIRECT = Path('runs/hrl-young-protected-departures-unrestricted-001.json')


def idle_target_and_cost(delta):
    low, high = min(delta), max(delta)
    idle = high <= 0 and low < 0
    # Charge the largest loss across the two delays for choosing the wrong action.
    return idle, max(1, -low if idle else high)


def fit_veto(rows, objective):
    if objective == 'two-gains':
        return fit(rows)
    if objective not in ('equal-cost', 'frame-cost'):
        raise ValueError('Unknown veto objective')
    targets, costs = zip(*(idle_target_and_cost(r['delta']) for r in rows))
    costs = costs if objective == 'frame-cost' else [1] * len(rows)
    costs = [c * r.get('state_weight', 1.) for r, c in zip(rows, costs)]
    totals = Counter()
    for row, cost in zip(rows, costs):
        totals[row['fingerprint']] += cost
    weights = np.array([c / (len(totals) * totals[r['fingerprint']]) for r, c in zip(rows, costs)])
    model = weighted_ridge(np.asarray([r['features'] for r in rows]),
                           np.asarray(targets, dtype=float)[:, None], weights)
    return dict(**model, objective=objective)


def should_veto(gate, x):
    if gate is None:
        return False
    scores = predict(gate, x)
    if 'objective' in gate:
        return scores.item() > 0.5
    return max(scores) < 0


class HarmVeto(RankedDeparture):
    def _veto_input(self, x):
        return x

    def _select(self, geometry, details):
        move = GeometryOrder._select(self, geometry, details)
        if details['first'] == 0 and move != 0:
            x = self._gate_features(geometry, move, details)
            details.update(move=move, departure_features=x)
            if should_veto(self.gate, self._veto_input(x)):
                details['proposed'] = 0
        return details['proposed']


class ContextHarmVeto(ContextOrder, HarmVeto):
    """Use the existing rank scores and causal clearance changes in the veto."""


class MarginHarmVeto(ContextHarmVeto):
    def _veto_input(self, x):
        return x[:len(FIELDS) + 1]


VETO_CLASSES = {'base': HarmVeto, 'margin': MarginHarmVeto, 'context': ContextHarmVeto}
FEATURE_SETS = {'base': FIELDS, 'margin': FIELDS + CONTEXT_FIELDS[:1], 'context': FIELDS + CONTEXT_FIELDS}


def signature(env):
    state = dict(frame=env.frame, position=env.position.tolist(), **stop_state(env))
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


def summary(env, reason):
    return summarize(dict(start=env.start, end=env.frame, outcome=reason, decisions=env.audit))


def reference_states(anchor, model, gate, case):
    env = prepare(anchor, model, gate, case['delay'])
    seen = set()
    while True:
        seen.add(signature(env))
        _, _, done, _, info = env.step(0)
        if done:
            if summary(env, info['outcome']) != case['protected']:
                raise ValueError('Protected reference differs')
            return seen


def trajectory(anchor, model, gate, case, roots, cache, reference, *, label_all, env_class=HarmVeto,
               archived=None):
    delay = case['delay']
    env = prepare(anchor, model, gate, delay, env_class=env_class)
    visits = []
    while True:
        d = env.audit[-1]
        if 'move' in d:
            base_key = signature(env)
            key = base_key
            if isinstance(env, ContextHarmVeto):
                payload = json.dumps([base_key, d['departure_features'][len(FIELDS):]])
                key = hashlib.sha256(payload.encode()).hexdigest()
            move = d['move']
            veto = selected(env) == 0
            visits.append(dict(state=key, frame=env.frame, outside_reference=key not in reference, veto=veto))
            if archived is not None:
                visits[-1]['base_state'] = base_key
            if label_all or veto:
                model_input = env._veto_input(d['departure_features'])
                if archived is not None and key not in roots:
                    prior = archived[base_key]
                    if prior['features'] != d['departure_features'][:len(FIELDS)] or prior['move'] != move:
                        raise ValueError('Original geometry or features differ')
                    if any(r['base_state'] == base_key for r in roots.values()):
                        for lag, arm in enumerate(prior['arms']):
                            for name, action in [('idle', 0), ('move', move)]:
                                if branch(env, action, lag, cache) != arm[name]:
                                    raise ValueError('Archived continuation differs on temporal variant')
                    roots[key] = dict(prior, base_state=base_key, features=model_input)
                elif key not in roots:
                    arms = [{n: branch(env, a, lag, cache) for n, a in [('idle', 0), ('move', move)]}
                            for lag in (0, 1)]
                    roots[key] = dict(frame=env.frame, position=env.position.tolist(), features=model_input,
                                      move=move, arms=arms, delta=[a['move']['end']-a['idle']['end'] for a in arms])
                if roots[key]['move'] != move or roots[key]['features'] != model_input:
                    raise ValueError('Departure state mismatch')
        _, _, done, _, info = env.step(0)
        if done:
            break
    result = summary(env, info['outcome'])
    if label_all and result != case['unrestricted']:
        raise ValueError('Direct geometry reference differs')
    for v in visits:
        if label_all or v['veto']:
            arm = roots[v['state']]['arms'][delay]['idle' if v['veto'] else 'move']
            if arm != {k:result[k] for k in ('outcome','end')}:
                raise ValueError('Natural handoff differs')
    return dict(start=case['start'], delay=delay, protected=case['protected'], direct=case['unrestricted'],
                result=result, visits=visits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=['planner','timing'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--labels', type=Path, nargs=2)
    parser.add_argument('--objective', choices=['two-gains', 'equal-cost', 'frame-cost'], default='two-gains')
    parser.add_argument('--features', choices=FEATURE_SETS, default='base')
    parser.add_argument('--attach-context', action='store_true',
                        help='Reproduce geometric paths and attach features to their archived labels')
    args = parser.parse_args()
    if args.attach_context and (not args.labels or args.features != 'context' or args.objective != 'two-gains'):
        parser.error('Attaching context requires geometry labels, context features, and no fitted veto')
    if args.features != 'base' and not args.labels:
        parser.error('Extended features require labels')
    if args.objective != 'two-gains' and not args.labels:
        parser.error('A veto objective requires geometric reference labels')
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    ref = json.loads(DIRECT.read_text())
    frozen = json.loads((RUN/'frozen.json').read_text())
    pilot = json.loads((PILOT/'frozen.json').read_text())
    models, hashes = load_models()
    gates = json.loads(FROZEN.read_text())['folds']
    old_path, anchors = RUN/'protection.json', MOTION/'labels.json'
    if (ref['frozen'] != digest(RUN/'frozen.json') or frozen['protection'] != digest(old_path)
            or frozen['pilot'] != digest(PILOT/'frozen.json') or pilot['gate'] != digest(FROZEN)
            or hashes['motion'] != pilot['parent'] or digest(anchors) != pilot['retention']):
        raise ValueError('Frozen inputs changed')
    gates_fit, groups = {}, {}
    if args.labels:
        rows = []
        for path in args.labels:
            labels = json.loads(path.read_text())
            if labels['direct'] != digest(DIRECT) or labels['labels']:
                raise ValueError('Incorrect source labels')
            expected_fields = FIELDS if args.attach_context or args.features == 'base' else FEATURE_SETS['context']
            if labels['fields'] != expected_fields:
                raise ValueError('Label feature schema differs')
            for group in labels['episodes']:
                h = group['fingerprint']
                if h in groups:
                    raise ValueError('Duplicate episode')
                groups[h] = group
                for r in group['states'].values():
                    if len(r['features']) != len(expected_fields):
                        raise ValueError('Label feature count differs')
                    rows.append(dict(r, fingerprint=h, features=r['features'][:len(FEATURE_SETS[args.features])]))
        if set(groups) != {c['fingerprint'] for c in ref['rows']}:
            raise ValueError('Incomplete label cohort')
        if not args.attach_context:
            gates_fit = {h:fit_veto([r for r in rows if r['fingerprint'] != h], args.objective) for h in groups}
    demos = []
    for filename, checksum in pilot['teacher_sources'].items():
        path = Path(filename)
        if digest(path) != checksum:
            raise ValueError('Teacher source differs')
        data = json.loads(path.read_text())
        demos.extend(demonstrations(data))
        if path.stem.split('-')[-2] == args.source:
            source = data['source']
    old = json.loads(old_path.read_text())
    retention = [dict(r, imitate=False, group='retention') for r in json.loads(anchors.read_text())]
    worker = load_worker()
    plan = json.loads((MOTION/'frozen.json').read_text())
    records = []
    for ep in load_capture(Path(source), plan['worker'], include_legacy_shadows=True):
        cases = [c for c in ref['rows'] if (c['source'], c['episode']) == (source, ep.number)]
        if not cases:
            continue
        h = fingerprint(ep)
        if any(c['fingerprint'] != h for c in cases):
            raise ValueError('Episode differs')
        model = train(models['motion'], retention+[r for r in demos if r['group'] != h],
                      top_two=protection([r for r in old if r['group'] != h])[0])[0]
        paths, states, cache = [], {}, {}
        for c in cases:
            anchor = CoverageEnv([ep], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=c['start'], delay=c['delay']))
            if args.labels:
                origin, = [p for p in groups[h]['paths'] if (p['start'],p['delay']) == (c['start'],c['delay'])]
                reference = {v['state'] for v in origin['visits']}
            else:
                reference = reference_states(anchor, model, gates[h], c)
            run = trajectory(anchor, model, gates_fit.get(h), c, states, cache, reference,
                             label_all=not args.labels or args.attach_context, env_class=VETO_CLASSES[args.features],
                             archived=groups[h]['states'] if args.attach_context else None)
            if args.attach_context:
                if [v['base_state'] for v in run['visits']] != [v['state'] for v in origin['visits']]:
                    raise ValueError('Original geometric visit sequence differs')
                for v, previous in zip(run['visits'], origin['visits']):
                    v['outside_reference'] = previous['outside_reference']
            paths.append(run)
            print(ep.number, c['start'], c['delay'], len(states), paths[-1]['result']['end'], flush=True)
        if args.attach_context:
            variants = Counter(r['base_state'] for r in states.values())
            if variants.keys() != groups[h]['states'].keys():
                raise ValueError('Missing geometric state')
            for r in states.values():
                r['state_weight'] = 1 / variants[r['base_state']]
        records.append(dict(fingerprint=h, episode=ep.number, states=states, paths=paths, gate=gates_fit.get(h)))
    if sum(len(g['paths']) for g in records) != (12 if args.source == 'planner' else 8):
        raise ValueError('Missing paths')
    inputs = {str(p):digest(p) for p in args.labels or []}
    save(args.output, dict(source=source, direct=digest(DIRECT), fields=FEATURE_SETS[args.features], objective=args.objective,
                           gain_cap=GAIN_CAP if args.objective == 'two-gains' else None, ridge=RIDGE,
                           labels={} if args.attach_context else inputs,
                           enriched_from=inputs if args.attach_context else {}, episodes=records))


if __name__ == '__main__':
    main()
