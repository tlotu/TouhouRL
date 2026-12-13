"""Hand a wide replanning teacher trajectory back to the frozen student after each hold."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from agent.replay_hrl import HOLD, PADDING
from agent.short_planner import TTC_WEIGHT, _score, plan
from scripts.audit_budget_refresh_teacher import HORIZON, WIDTH
from scripts.audit_pre_stop_turns import OFFSETS, PREVIOUS, evaluate, load_timing_episode
from scripts.audit_training_escape import fork_env
from scripts.audit_departure_stop_recovery import stop_state
from scripts.evaluate_replay_budget import small_search
from scripts.train_replay_hrl import digest


REFERENCE = Path('runs/hrl-young-pre-stop-turns-001.json')
CONTROL_FRAMES = 64


def student_finish(origin):
    env = fork_env(origin)
    begin = len(env.audit)
    while True:
        _, _, done, _, info = env.step(0)
        if done:
            break
    if any(len(d['shortlist']) > 2 or d['checked'] > 20 for d in env.audit[begin:]):
        raise ValueError('Student continuation exceeded the frozen budget')
    return dict(end=env.frame, outcome=info['outcome'], position=env.position.tolist())


def inspect_teacher(origin, stop, *, describe_state=None, shortlist_only=False):
    baseline = student_finish(origin)
    if stop is not None and any(baseline[k] != stop[k] for k in baseline):
        raise ValueError('Student-only endpoint differs')
    env = fork_env(origin)
    steps = []
    reason = 'control_limit'
    while env.frame - origin.frame < CONTROL_FRAMES:
        frame = env.frame
        scene = replace(env.scene, player_radius=env.scene.player_radius + PADDING)
        result = plan(scene, width=WIDTH, horizon_override=HORIZON, smooth=False,
                      input_buffer=env.buffer, previous_action=env.buffer.requested, switch_delay=env.fixed_delay)
        allowed = set()
        small_search(env.scene, env.belief, env.full_ranking, 2, verified=allowed)
        routes = [rt for rt in result.candidates if rt.actions[0] in allowed]
        row = dict(frame=frame, position=env.position.tolist(), ranking=env.full_ranking,
                   student=env.choices[0].route.actions[0] if env.choices else None,
                   teacher_checked=result.checked_edges, stop_reason=result.stop_reason,
                   verified=sorted(allowed))
        if describe_state is not None:
            row.update(describe_state(env))
        steps.append(row)
        if shortlist_only:
            row['wide_first_actions'] = sorted({rt.actions[0] for rt in routes})
            routes = [rt for rt in routes if rt.actions[0] in env.full_ranking[:2]]
        if routes:
            route = max(routes, key=lambda rt: _score(rt, None, TTC_WEIGHT))
            action = route.actions[0]
            row['planned_frames'] = len(route.actions)*HOLD
        elif shortlist_only and env.choices:
            action = row['student']
            row['student_fallback'] = True
        else:
            reason = 'no_certified_teacher_candidate'
            break
        env.choices, _ = small_search(env.scene, env.belief, [action], 2)
        if not env.choices or env.choices[0].route.actions[0] != action:
            raise ValueError('Teacher action failed its execution certificate')
        _, _, done, _, info = env.step(0)
        if env.history[-1]['request'] != action or env.history[-1]['frame'] != frame:
            raise ValueError('Unexpected executed teacher hold')
        row.update(action=action, after=env.frame)
        if done:
            reason = info['outcome']
            break
        row['handoff'] = student_finish(env)
    return dict(start=origin.frame, baseline=baseline, steps=steps, teacher_end=env.frame, reason=reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offset', type=int, choices=OFFSETS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    ref = json.loads(REFERENCE.read_text())
    if ref['previous'] != digest(PREVIOUS):
        raise ValueError('Archived comparison changed')
    targets = {p['states'][str(args.offset)] for p in ref['paths']}
    runs = []
    seen = []

    def probe(env, actions, original, stop):
        index = len(seen)
        old = ref['states'][index]
        physical = dict(frame=env.frame, position=env.position.tolist(), delay=env.fixed_delay,
                        original=original, **stop_state(env))
        if json.loads(json.dumps(physical)) != {k: old[k] for k in physical}:
            raise ValueError('Archived root state changed')
        seen.append(index)
        if index in targets:
            runs.append(dict(index=index, **inspect_teacher(env, stop)))
            print(index, runs[-1]['teacher_end'], runs[-1]['reason'], flush=True)
        return old['trials']

    inputs = load_timing_episode()
    states, paths = evaluate(*inputs, probe_state=probe)
    if (len(states) != len(ref['states']) or json.loads(json.dumps(paths)) != ref['paths']
            or {r['index'] for r in runs} != targets):
        raise ValueError('Incomplete archived cohort')
    with args.output.open('x') as stream:
        json.dump(dict(reference=digest(REFERENCE), width=WIDTH, horizon=HORIZON, max_teacher=CONTROL_FRAMES,
                       offset=args.offset, threshold=ref['prior_best'], trace_end=inputs[0].end, runs=runs),
                  stream, allow_nan=False)


if __name__ == '__main__':
    main()
