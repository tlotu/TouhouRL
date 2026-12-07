"""Compare first executed divergences and one-hold handoffs on completed baseline paths."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_budget_capture_ties import fingerprint
from scripts.audit_training_escape import fork_env
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_continuation import student_env
from scripts.train_budget_first_miss import SPLIT, load_worker
from scripts.train_budget_ranker import CoverageEnv
from scripts.train_replay_hrl import BASE, digest, load_capture


def chosen(env):
    return env.choices[0].route.actions[0] if env.choices else None


def step(env):
    _, _, done, _, info = env.step(0)
    return dict(end=env.frame, outcome=info['outcome']) if done else None


def finish(env, result=None):
    while result is None:
        result = step(env)
    return result


def shared_state(base, candidate):
    if (base.frame != candidate.frame or base.buffer != candidate.buffer or base.belief != candidate.belief
            or not np.array_equal(base.position, candidate.position)):
        raise ValueError('Physical state differs within a shared prefix')


def until_divergence(base, candidate):
    while True:
        shared_state(base, candidate)
        if chosen(base) != chosen(candidate):
            return None
        first, second = step(base), step(candidate)
        if first != second:
            raise ValueError('Shared action produced different termination')
        if first:
            shared_state(base, candidate)
            return first


def decision(env):
    top = env.audit[-1]['shortlist']
    verified = set()
    _, checked = small_search(env.scene, env.belief, top, 2, verified=verified)
    if (checked > 20 or len(top) > 2 or checked != env.audit[-1]['checked']
            or next((a for a in top if a in verified), None) != chosen(env)):
        raise ValueError('Short search differs')
    return dict(shortlist=top, verified=sorted(verified), chosen=chosen(env))


def describe(base, candidate):
    old, new = decision(base), decision(candidate)
    move = old['chosen']
    if move is None:
        raise ValueError('The baseline path should reach the capture end')
    if move not in new['shortlist']:
        kind = 'omitted'
    elif move in new['verified']:
        kind = 'passed_but_ranked_after_winner'
    else:
        raise ValueError('Same action had inconsistent verification')
    return dict(frame=base.frame, position=base.position.tolist(), buffer=asdict(base.buffer),
                belief=[asdict(q) for q in sorted(base.belief, key=lambda q: (q.requested, q.applied, q.pending))],
                base=old, candidate=new, kind=kind)


def override(env, move):
    if move is None:
        env.choices = ()
    else:
        env.choices, _ = small_search(env.scene, env.belief, [move], 2)
        if chosen(env) != move:
            raise ValueError('Forced request failed verification')


def inspect(anchor, models, delay):
    base, candidate = [student_env(anchor, delay, model) for model in models]
    matched = until_divergence(base, candidate)
    if matched:
        return dict(base=matched, candidate=matched, first=None)
    first = describe(base, candidate)
    repaired, reverse = fork_env(candidate), fork_env(base)
    override(repaired, chosen(base))
    override(reverse, chosen(candidate))
    initial, repaired_initial = step(base), step(repaired)
    if initial != repaired_initial:
        raise ValueError('Corrected request did not reproduce baseline step')
    shared_state(base, repaired)
    matched = initial or until_divergence(base, repaired)
    second = None if matched else describe(base, repaired)
    return dict(first=first, base=finish(base, matched), candidate=finish(candidate),
                base_once_then_candidate=finish(repaired, matched), candidate_once_then_base=finish(reverse),
                next_after_correction=second)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    torch.set_num_threads(1)
    frozen = json.loads((args.candidate / 'frozen.json').read_text())
    evaluation = args.candidate / 'evaluation.json'
    report = json.loads(evaluation.read_text())
    split = json.loads(SPLIT.read_text())
    if (digest(BASE) != frozen['worker'] or digest(SPLIT) != frozen['split']
            or report['checkpoint'] != frozen['checkpoint']):
        raise ValueError('Frozen experiment differs')
    parent = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    models = (load_student(PREVIOUS, parent['checkpoint'], frozen['parent'], frozen['inputs']),
              load_student(args.candidate, 'student.pt', frozen['checkpoint'], frozen['inputs']))
    cases = [c for c in report['cases'] if c['base']['outcome'] == 'trace_end'
             and c['candidate']['outcome'] != 'trace_end']
    for r in split['runs']:
        if r['split'] == 'training' and r['outcome'] == 'trace_end':
            cases.append(dict(**r, group='training', base=r))
    worker = load_worker()
    rows = []
    for source in sorted({c['source'] for c in cases}):
        path = Path(source)
        if digest(path) != report['sources'][source]:
            raise ValueError('Capture changed')
        episodes = {ep.number: ep for ep in load_capture(path, frozen['worker'], cached_shadow=source in split['sources'])}
        for case in (c for c in cases if c['source'] == source):
            ep = episodes[case['episode']]
            training = case['group'] == 'training'
            h = fingerprint(ep)
            if (h in frozen['train_hashes']) != training or h != case.get('episode_hash', h):
                raise ValueError('Episode split differs')
            anchor = CoverageEnv([ep], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=case['start'], delay=case['delay']))
            result = inspect(anchor, models, case['delay'])
            for name in ('base', 'candidate'):
                if name in case and result[name] != {k: case[name][k] for k in ('end', 'outcome')}:
                    raise ValueError('Archived outcome differs')
            origin = {k: case[k] for k in ('group', 'source', 'episode', 'start', 'delay')}
            rows.append(dict(**origin, episode_hash=h, **result))
            print(*origin.values(), result['candidate'], (result['first'] or {}).get('kind'), flush=True)
    with args.output.open('x') as stream:
        json.dump(dict(checkpoint=frozen['checkpoint'], parent=frozen['parent'], split=frozen['split'],
                       evaluation=digest(evaluation), counts=Counter(r['group'] for r in rows), rows=rows),
                  stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
