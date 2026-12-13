"""Compare expanded and previous gates with matched rankers and path-level controls."""
import argparse
from pathlib import Path

import torch

from scripts.evaluate_harmful_departures import (
    CoverageEnv, DIRECT, MOTION, PILOT, RUN, ContextHarmVeto, demonstrations, digest, fingerprint,
    fit_veto, load_capture, load_models, load_worker, prepare, protection, save, summary, train,
)
from scripts.expand_geometric_departures import MODEL, SOURCES, read


def replay(anchor, model, gate, delay):
    env = prepare(anchor, model, gate, delay, env_class=ContextHarmVeto)
    while True:
        _, _, done, _, info = env.step(0)
        if done:
            return summary(env, info['outcome'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=[*SOURCES, 'planner', 'timing'])
    parser.add_argument('--folder', type=Path, required=True)
    args = parser.parse_args()
    folder, source = args.folder, args.source
    review = read(folder/'review-plan.json')
    if review['collection'] != digest(folder/'plan.json'):
        raise ValueError('Collection plan changed')
    plan = read(folder/'plan.json')
    if plan['direct'] != digest(DIRECT) or plan['frozen_gate'] != digest(MODEL):
        raise ValueError('Reference changed')
    output = folder/f'review-{source}.json'
    if output.exists():
        parser.error('Output exists')
    added = source in SOURCES
    shards = {name:read(folder/f'{name}.json') for name in SOURCES}
    extra = []
    for name, shard in shards.items():
        if shard['plan'] != review['collection']:
            raise ValueError('Training data changed')
        if not added or name != source:
            for ep in shard['episodes']:
                extra.extend(dict(r, fingerprint=ep['fingerprint']) for r in ep['states'])
    original = []
    for filename, checksum in review['labels'].items():
        if digest(Path(filename)) != checksum:
            raise ValueError('Original labels changed')
        for g in read(Path(filename))['episodes']:
            original.extend(dict(r, fingerprint=g['fingerprint']) for r in g['states'].values())
    torch.set_num_threads(1)
    worker = load_worker()
    base = load_models()[0]['motion']
    if added:
        capture = Path(plan['sources'][source]['path'])
        if digest(capture) != plan['sources'][source]['sha256'] or digest(RUN/'student.pt') != plan['ranker']:
            raise ValueError('Frozen data changed')
        base.load_state_dict(torch.load(RUN/'student.pt', weights_only=True))
        groups = shards[source]['episodes']
    else:
        control = read(Path(f'runs/hrl-young-veto-context-{source}-001.json'))
        if control['labels'] != review['labels'] or control['direct'] != plan['direct']:
            raise ValueError('Old fold control differs')
        capture, groups = Path(control['source']), control['episodes']
        frozen, pilot = read(RUN/'frozen.json'), read(PILOT/'frozen.json')
        if (frozen['pilot'] != digest(PILOT/'frozen.json') or frozen['protection'] != digest(RUN/'protection.json')
                or pilot['retention'] != digest(MOTION/'labels.json')):
            raise ValueError('Ranker inputs changed')
        old = read(RUN/'protection.json')
        retention = [dict(r, imitate=False, group='retention') for r in read(MOTION/'labels.json')]
        demos = []
        for filename, checksum in pilot['teacher_sources'].items():
            if digest(Path(filename)) != checksum:
                raise ValueError('Demonstrations changed')
            demos.extend(demonstrations(read(Path(filename))))
    records = []
    for ep in load_capture(capture, plan['worker'], include_legacy_shadows=not added):
        h = fingerprint(ep)
        group = next((g for g in groups if g['fingerprint'] == h), None)
        if group is None:
            continue
        orig_fit = [r for r in original if r['fingerprint'] != h]
        rows = orig_fit + extra
        if any(r['fingerprint'] == h for r in rows):
            raise ValueError('Target episode in gate training')
        gate = fit_veto(rows, review['objective'])
        prior = read(MODEL)['gate'] if added else group['gate']
        model = base if added else train(base, retention+[r for r in demos if r['group'] != h],
                                         top_two=protection([r for r in old if r['group'] != h])[0])[0]
        paths = []
        for c in group['paths']:
            if c.get('status') == 'uncalibrated':
                continue
            anchor = CoverageEnv([ep], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=c['start'], delay=c['delay']))
            direct = replay(anchor, model, None, c['delay'])
            previous = replay(anchor, model, prior, c['delay'])
            if direct != c['direct'] or previous != c['frozen' if added else 'result']:
                raise ValueError('Control path differs')
            paths.append(dict(start=c['start'], delay=c['delay'], direct=direct, prior=previous,
                              expanded=replay(anchor, model, gate, c['delay'])))
        records.append(dict(episode=ep.number, fingerprint=h, training_groups=sorted({r['fingerprint'] for r in rows}),
                            gate=gate, paths=paths))
    if len(records) != len(groups):
        raise ValueError('Missing episode')
    save(output, dict(plan=digest(folder/'review-plan.json'), source=str(capture),
                      shards={n:digest(folder/f'{n}.json') for n in SOURCES}, episodes=records))


if __name__ == '__main__':
    main()
