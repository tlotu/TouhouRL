"""Label verified right/idle pairs with four frozen-parent continuations."""
import argparse
from pathlib import Path

import torch

from scripts.audit_departure_stop_recovery import stop_state
from scripts.audit_protected_departures import branch, state_key
from scripts.audit_sequence_pilot_handoffs import prepare, selected
from scripts.compare_verified_order import GeometryOrder, MOTION, fingerprint, load_capture
from scripts.distill_right_idle_scores import OUT, anchor_at, digest, load_nets, load_worker, read, save


REFERENCE = Path('runs/hrl-young-verified-order-training-001.json')
WINDOW = 128


class LabelAudit(GeometryOrder):
    def _rank_scored(self, scores, features, allowed):
        self.full_ranking = sorted(allowed, key=lambda a: (-scores[a], a))
        self.student_input = features
        return super()._rank_scored(scores, features, allowed)


def collect(ep, cases, worker, parent):
    roots, indices, cache, paths = [], {}, {}, []
    for case in cases:
        delay = case['delay']
        env = prepare(anchor_at(ep, worker, case), parent, None, delay, env_class=LabelAudit)
        windows, visits = set(), []
        while True:
            decision = env.audit[-1]
            bucket = (env.frame-env.start)//WINDOW
            geometry = decision.get('geometry', {})
            if len(decision['shortlist']) > 2 or decision['checked'] > 20:
                raise ValueError('Parent exceeded the search budget')
            if set(geometry) == {0, 3} and bucket not in windows:
                windows.add(bucket)
                key = (state_key(env), env.student_input.tobytes())
                if key not in indices:
                    arms = [{name: branch(env, action, lag, cache) for name, action in [('idle', 0), ('right', 3)]}
                            for lag in (0, 1)]
                    gains = [arm['right']['end'] - arm['idle']['end'] for arm in arms]
                    indices[key] = len(roots)
                    roots.append(dict(frame=env.frame, position=env.position.tolist(), **stop_state(env),
                                      features=env.student_input.tolist(), geometry=geometry, parent=selected(env),
                                      trials=arms, right_minus_idle=gains))
                visits.append(indices[key])
            _, _, done, _, info = env.step(0)
            if done:
                break
        control = dict(end=env.frame, outcome=info['outcome'])
        for index in visits:
            root = roots[index]
            name = 'right' if root['parent'] == 3 else 'idle'
            if root['trials'][delay][name] != control:
                raise ValueError('Matched natural continuation differs')
        paths.append(dict(start=case['start'], delay=delay, visits=visits, **control))
    return dict(episode=ep.number, fingerprint=fingerprint(ep), roots=roots, paths=paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=['cache', 'switch-guard'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = Path(f'runs/laser-planner-{args.source}-shadow.jsonl')
    reference = read(REFERENCE)
    frozen = read(MOTION/'frozen.json')
    if set(reference['episodes']) != set(frozen['train_hashes']) or digest(path) != reference['sources'][str(path)]:
        raise ValueError('Training split or recording changed')
    external = {r['fingerprint'] for r in read(OUT/'external-support.json')['paths']}
    held = {r['group'] for r in read(OUT/'held.json')['paths']}
    if (external | held).intersection(reference['episodes']):
        raise ValueError('Training episode overlaps evaluation')
    parent, worker = load_nets()['parent'], load_worker()
    cases = [c for c in reference['cases'] if c['source'] == str(path)]
    records = []
    for ep in load_capture(path, frozen['worker'], cached_shadow=True):
        wanted = [c for c in cases if c['episode'] == ep.number]
        if not wanted:
            continue
        if fingerprint(ep) not in reference['episodes']:
            raise ValueError('Unexpected episode')
        record = collect(ep, wanted, worker, parent)
        records.append(record)
        print(args.source, ep.number, len(record['roots']), flush=True)
    if sum(len(r['paths']) for r in records) != len(cases):
        raise ValueError('Missing training paths')
    save(OUT/f'paired-labels-{args.source}.json', dict(source=str(path), capture=digest(path),
         reference=digest(REFERENCE), parent_checkpoint_bundle=digest(OUT/'student.pt'), window=WINDOW,
         sampling='first jointly verified original right/idle pair per window on each parent path',
         episodes=records))


if __name__ == '__main__':
    main()
