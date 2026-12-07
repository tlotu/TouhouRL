"""Measure verified action pairs near the first divergence on successful training paths."""
import argparse
from copy import copy
from dataclasses import asdict
import json
from pathlib import Path

import torch

from agent.direction_buffer import DirectionBuffer
from agent.replay_hrl import HOLD, rebase
from scripts.audit_budget_capture_ties import fingerprint
from scripts.audit_budget_extended_ties import run_direction
from scripts.audit_filtered_losses import chosen
from scripts.audit_first_miss_returns import preference
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_continuation import student_env
from scripts.train_budget_first_miss import SPLIT, inputs, load_worker, ranking
from scripts.train_budget_ranker import CoverageEnv
from scripts.train_replay_hrl import BASE, digest, load_capture


FILTERED = Path('runs/hrl-young-first-miss-filtered-001')
AUDIT = Path('runs/hrl-young-filtered-losses-001.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output already exists')
    torch.set_num_threads(1)
    plan = json.loads((FILTERED / 'frozen.json').read_text())
    split = json.loads(SPLIT.read_text())
    audit = json.loads(AUDIT.read_text())
    if (digest(SPLIT) != plan['split'] or digest(BASE) != plan['worker']
            or audit['checkpoint'] != plan['checkpoint'] or audit['parent'] != plan['parent']):
        raise ValueError('Frozen inputs differ')
    parent = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    base = load_student(PREVIOUS, parent['checkpoint'], plan['parent'], plan['inputs'])
    filtered = load_student(FILTERED, 'student.pt', plan['checkpoint'], plan['inputs'])
    cases = [r for r in audit['rows'] if r['group'] == 'training']
    def key(r):
        return tuple(r[k] for k in ('source', 'episode', 'start', 'delay'))
    if sorted(map(key, cases)) != sorted(key(r) for r in split['runs']
                                          if r['split'] == 'training' and r['outcome'] == 'trace_end'):
        raise ValueError('Training case selection differs')
    worker = load_worker()
    rows, cache = [], {}
    for source, checksum in split['sources'].items():
        path = Path(source)
        if digest(path) != checksum:
            raise ValueError('Capture changed')
        episodes = {ep.number: ep for ep in load_capture(path, plan['worker'], cached_shadow=True)}
        for case in (r for r in cases if r['source'] == source):
            ep = episodes[case['episode']]
            if fingerprint(ep) != case['episode_hash'] or case['episode_hash'] not in plan['train_hashes']:
                raise ValueError('Training episode differs')
            anchor = CoverageEnv([ep], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=case['start'], delay=case['delay']))
            env = student_env(anchor, case['delay'], base)
            first = case['first']
            if first is None:
                continue
            while env.frame < first['frame']:
                if env.step(0)[2]:
                    raise ValueError('Unexpected prefix termination')
            for offset in range(4):
                if env.frame != first['frame'] + offset * HOLD:
                    raise ValueError('Unexpected decision frame')
                obs = rebase(ep.samples[env.frame].observation, env.position)
                x, legal = inputs(env, obs)
                old = chosen(env)
                top = ranking(filtered, x, legal)
                choices, _ = small_search(env.scene, env.belief, top, 2)
                new = choices[0].route.actions[0] if choices else None
                if offset == 0:
                    def queue(q):
                        return DirectionBuffer(q['requested'], q['applied'], tuple(q['pending']))
                    if (env.position.tolist() != first['position'] or env.buffer != queue(first['buffer'])
                            or env.belief != {queue(q) for q in first['belief']} or top != first['candidate']['shortlist']
                            or old != first['base']['chosen'] or new != first['candidate']['chosen']):
                        raise ValueError('Archived divergence differs')
                row = dict(source=source, episode=ep.number, start=case['start'], delay=case['delay'],
                           frame=env.frame, offset=offset, base=old, filtered=new, top=top,
                           position=env.position.tolist(), buffer=asdict(env.buffer),
                           features=x.tolist(), legal=legal.tolist())
                if old is None:
                    raise ValueError('Baseline should reach the end')
                if old != new and new is not None:
                    root = copy(env)
                    root.model = filtered
                    state = (source, ep.number, env.frame, tuple(env.position), env.buffer, env.belief)
                    trials = []
                    for action in (old, new):
                        cache_key = (state, action)
                        if cache_key not in cache:
                            cache[cache_key] = [run_direction(root, action, delay, ep.end - env.frame)
                                                for delay in (0, 1)]
                        trials.append(cache[cache_key])
                    if any(t is None for pair in trials for t in pair):
                        raise ValueError('Unverified pair')
                    if offset == 0:
                        for pair, expected in zip(trials, ('base_once_then_candidate', 'candidate')):
                            t = pair[case['delay']]
                            if (env.frame + t['frames'], t['outcome']) != tuple(case[expected][k]
                                                                                for k in ('end', 'outcome')):
                                raise ValueError('Archived branch differs')
                    delta = [a['frames'] - b['frames'] for a, b in zip(*trials)]
                    label = preference(delta)
                    winner = old if label == 'teacher' else new if label == 'student' else None
                    row.update(trials=trials, delta_base_minus_filtered=delta, winner=winner)
                rows.append(row)
                if env.step(0)[2]:
                    break
            print(ep.number, case['start'], case['delay'], len(cache), flush=True)
    with out.open('x') as stream:
        json.dump(dict(checkpoint=plan['checkpoint'], audit=digest(AUDIT), training_cases=len(cases),
                       unique_branches=2 * len(cache), rows=rows), stream, allow_nan=False)


if __name__ == '__main__':
    main()
