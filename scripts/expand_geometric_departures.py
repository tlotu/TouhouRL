"""Freeze, collect and compare geometric departure labels on six additional training episodes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from scripts.audit_protected_departures import branch
from scripts.collect_added_departures import PREFIXES, protected_hashes
from scripts.compare_verified_order import GeometryOrder, rollout
from scripts.evaluate_harmful_departures import (
    ContextHarmVeto, CoverageEnv, DIRECT, FEATURE_SETS, MOTION, RUN, digest, fingerprint,
    load_capture, load_models, load_worker, prepare, save, signature, summary, summarize,
)


MODEL = Path('runs/hrl-young-veto-context-pooled-001/frozen.json')
HELD = MODEL.parent/'held.json'
SOURCES = ('leaf', 'reuse')
RULE = 'All direct geometry visits with verified idle first and a verified movement selected second'


def read(path):
    return json.loads(path.read_text())


def freeze(folder):
    old = {r['fingerprint'] for r in read(DIRECT)['rows']}
    held = {r['fingerprint'] for r in read(HELD)['rows']}
    excluded = old | held | protected_hashes()
    sources = {}
    for name in SOURCES:
        archive = read(Path(f'runs/hrl-young-idle-added-{name}-001.json'))
        capture = Path(archive['source'])
        ids = set(archive['episodes'].values())
        if len(ids) != 3 or ids & excluded or digest(capture) != archive['sha256']:
            raise ValueError('Training capture overlaps another split or has changed')
        excluded.update(ids)
        sources[name] = dict(path=str(capture), sha256=archive['sha256'], episodes=archive['episodes'])
    model = read(MODEL)
    if model['ranker'] != digest(RUN/'student.pt') or model['fields'] != FEATURE_SETS['context']:
        raise ValueError('Frozen candidate changed')
    folder.mkdir(exist_ok=False)
    save(folder/'plan.json', dict(sources=sources, direct=digest(DIRECT), frozen_gate=digest(MODEL),
                                  ranker=model['ranker'], worker=read(MOTION/'frozen.json')['worker'],
                                  old_groups=sorted(old), held_groups=sorted(held), starts_delays=PREFIXES,
                                  rule=RULE, branch_delays=[0,1], fields=model['fields'], continuation='GeometryOrder'))


def label_path(anchor, model, case, reference, roots, cache):
    start, delay = case
    env = prepare(anchor, model, None, delay, env_class=ContextHarmVeto)
    visits = []
    while True:
        d = env.audit[-1]
        if 'move' in d:
            move = d['move']
            if list(d['geometry']) != [0, move] or d['shortlist'] != [0, move] or d['proposed'] != move:
                raise ValueError('Departure is not a verified geometric disagreement')
            x = d['departure_features']
            base = signature(env)
            # Keep causal history variants separate even when the geometric input matches.
            key = (base, tuple(x))
            if key not in roots:
                arms = [{label:branch(env, action, lag, cache) for label,action in [('idle',0),('move',move)]}
                        for lag in (0,1)]
                roots[key] = dict(index=len(roots), base_state=base, frame=env.frame, position=env.position.tolist(),
                                  move=move, features=x, arms=arms, delta=[a['move']['end']-a['idle']['end'] for a in arms])
            row = roots[key]
            if row['arms'][delay]['move'] != {k:reference[k] for k in ('end','outcome')}:
                raise ValueError('Native movement failed to reproduce full rollout')
            visits.append(row['index'])
        _, _, done, _, info = env.step(0)
        if done:
            break
    if summary(env, info['outcome']) != reference:
        raise ValueError('Annotated rollout differs from direct geometry')
    return visits


def collect(folder, name):
    plan_path = folder/'plan.json'
    plan = read(plan_path)
    output = folder/(name+'.json')
    source = plan['sources'][name]
    capture = Path(source['path'])
    if output.exists() or plan['rule'] != RULE or plan['branch_delays'] != [0,1]:
        raise ValueError('Output exists or collection plan changed')
    if (digest(capture) != source['sha256'] or digest(MODEL) != plan['frozen_gate']
            or digest(RUN/'student.pt') != plan['ranker']):
        raise ValueError('Frozen source or model changed')
    torch.set_num_threads(1)
    model = load_models()[0]['motion']
    model.load_state_dict(torch.load(RUN/'student.pt', weights_only=True))
    gate = read(MODEL)['gate']
    worker = load_worker()
    episodes = []
    for ep in load_capture(capture, plan['worker']):
        h = fingerprint(ep)
        if source['episodes'][str(ep.number)] != h:
            raise ValueError('Unexpected episode')
        paths, roots, cache = [], {}, {}
        for start, delay in plan['starts_delays']:
            if start not in ep.priors:
                paths.append(dict(start=start,delay=delay,status='uncalibrated'))
                continue
            anchor = CoverageEnv([ep], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=start, delay=delay))
            direct = summarize(rollout(anchor, delay, model, env_class=GeometryOrder))
            visits = label_path(anchor, model, (start, delay), direct, roots, cache)
            env = prepare(anchor, model, gate, delay, env_class=ContextHarmVeto)
            while True:
                _, _, done, _, info = env.step(0)
                if done:
                    break
            paths.append(dict(start=start, delay=delay, status='replayed', direct=direct,
                              frozen=summary(env,info['outcome']), visits=visits))
            print(name, ep.number, start, delay, len(visits), len(roots), flush=True)
        counts = Counter(r['base_state'] for r in roots.values())
        for r in roots.values():
            r['state_weight'] = 1/counts[r['base_state']]
        episodes.append(dict(episode=ep.number, fingerprint=h, end=ep.end, paths=paths, states=list(roots.values())))
    if {e['fingerprint'] for e in episodes} != set(source['episodes'].values()):
        raise ValueError('Incomplete source')
    save(output, dict(plan=digest(plan_path), source=str(capture), episodes=episodes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['freeze', *SOURCES])
    parser.add_argument('--folder', required=True, type=Path)
    args = parser.parse_args()
    if args.action == 'freeze':
        freeze(args.folder)
    else:
        collect(args.folder, args.action)


if __name__ == '__main__':
    main()
