"""Check all subsets of the shortest archived teacher prefix that reaches the trace endpoint."""
import argparse
import json
from pathlib import Path

import torch

from scripts.audit_departure_stop_recovery import stop_state
from scripts.audit_pre_stop_teacher import REFERENCE, student_finish
from scripts.audit_pre_stop_turns import OFFSETS, evaluate
from scripts.audit_second_stop_recovery import load_timing_episode
from scripts.audit_training_escape import fork_env
from scripts.evaluate_replay_budget import small_search
from scripts.train_replay_hrl import digest


def replay(root, steps, mask):
    env = fork_env(root)
    applied = []
    for i, step in enumerate(steps):
        if env.frame != step['frame']:
            raise ValueError('Unexpected scripted decision time')
        if mask & (1 << i):
            action = step['action']
            if action not in env.full_ranking:
                return dict(end=env.frame, outcome='scripted_action_illegal', applied=applied)
            choices, _ = small_search(env.scene, env.belief, [action], 2)
            if not choices:
                return dict(end=env.frame, outcome='scripted_action_unverified', applied=applied)
            if not env.choices or env.choices[0].route.actions[0] != action:
                applied.append(dict(frame=env.frame, action=action, rank=env.full_ranking.index(action)+1))
            env.choices = choices
        _, _, done, _, info = env.step(0)
        if done:
            return dict(end=env.frame, outcome=info['outcome'], applied=applied)
    return dict(**student_finish(env), handoff_position=env.position.tolist(), applied=applied)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    ref = json.loads(REFERENCE.read_text())
    winners, sources = [], {}
    for offset in OFFSETS:
        path = Path(f'runs/hrl-young-pre-stop-teacher-{offset}-001.json')
        data = json.loads(path.read_text())
        if data['reference'] != digest(REFERENCE):
            raise ValueError('Teacher reference differs')
        sources[str(path)] = digest(path)
        for r in data['runs']:
            for i, step in enumerate(r['steps']):
                if step.get('handoff', {}).get('outcome') == 'trace_end':
                    winners.append((i+1, r['index'], r))
                    break
    n, selected, run = min(winners, key=lambda x: x[:2])
    if n > 10:
        raise ValueError('Prefix too long for exhaustive subsets')
    steps = run['steps'][:n]
    trials = []
    seen = []

    def probe(env, actions, original, stop):
        index = len(seen)
        seen.append(index)
        state = ref['states'][index]
        if index == selected:
            physical = dict(frame=env.frame, position=env.position.tolist(), delay=env.fixed_delay,
                            original=original, **stop_state(env))
            if json.loads(json.dumps(physical)) != {k:state[k] for k in physical}:
                raise ValueError('Selected demonstration starts at a different state')
            for mask in range(1 << n):
                result = replay(env, steps, mask)
                trials.append(dict(mask=mask, **result))
            for trial, expected in [(trials[0],run['baseline']), (trials[-1],steps[-1]['handoff'])]:
                if any(trial[k] != expected[k] for k in ('end','outcome')):
                    raise ValueError('Control or complete teacher prefix changed')
        return state['trials']

    evaluate(*load_timing_episode(), probe_state=probe)
    if len(trials) != 1 << n:
        raise ValueError('Missing subset trials')
    with args.output.open('x') as stream:
        json.dump(dict(sources=sources, index=selected, steps=steps, trials=trials),stream,allow_nan=False)


if __name__ == '__main__':
    main()
