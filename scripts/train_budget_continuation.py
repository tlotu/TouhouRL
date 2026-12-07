"""Label pre-stop directions by realized student continuation on training captures."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from agent.replay_hrl import HOLD, rebase
from scripts.audit_training_escape import fork_env
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_budget_third_capture import evaluate_capture
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_groups import make_row, short_set
from scripts.train_budget_ranker import FULL, GRID, REFERENCE, SEED, StudentEnv, fit, offline, rollout, teacher_data
from scripts.train_replay_hrl import TEST, TRAIN, digest
from scripts.train_replay_mixed_windows import CoverageEnv, restore


HORIZON = 60
LOOKBACK = (4, 8, 16)


def student_env(anchor, delay, model):
    env, _ = restore(anchor, duration=None)
    env.__class__ = StudentEnv
    env.fixed_delay, env.model, env.audit = delay, model, []
    env._prepare()
    return env


def continuation(root, action, delay):
    env = fork_env(root)
    start = env.frame
    env.fixed_delay = delay
    env.limit = min(start + HORIZON, env.episode.end)
    env.choices, _ = small_search(env.scene, env.belief, [action], 2)
    if not env.choices:
        raise AssertionError('Forced direction failed verification')
    while True:
        _, _, done, _, result = env.step(0)
        if done:
            break
    return dict(delay=delay, frames=env.frame-start, outcome=result['outcome'])


def labels(anchor, delay, model, run):
    rows, records = [], []
    if run['outcome'] != 'no_verified_route':
        return rows, records
    env = student_env(anchor, delay, model)
    for move in run['history']:
        if env.frame != move['frame'] or env.choices[0].route.actions[0] != move['request']:
            raise AssertionError('Student prefix mismatch')
        if run['end'] - env.frame in LOOKBACK:
            obs = rebase(env.episode.samples[env.frame].observation, env.position)
            actions = short_set(env, obs)
            if len(actions) >= 2:
                trials = {a: [continuation(env, a, d) for d in (0, 1)] for a in actions}
                scores = {a: sum(b['frames'] for b in branches)/2 for a, branches in trials.items()}
                actual = trials[move['request']][delay]
                if actual['frames'] != run['end'] - env.frame or actual['outcome'] != run['outcome']:
                    raise AssertionError('Unchanged request did not reproduce original stop')
                records.append(dict(source=env.episode.source, episode=env.episode.number, start=anchor.frame,
                                    prefix_delay=delay, stop=run['end'], frame=env.frame, move=move['request'],
                                    position=env.position.tolist(), buffer=asdict(env.buffer), trials=trials, scores=scores))
                if len(set(scores.values())) > 1:
                    rows.append(make_row(env, obs, scores))
        env.step(0)
    return rows, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    parent_path = PREVIOUS / 'report.json'
    parent = json.loads(parent_path.read_text())
    sources, anchors, data, _ = teacher_data()
    sources.update({str(p): digest(p) for p in (REFERENCE, FULL, GRID)})
    if sources != parent['sources'] or set(data) != set(map(str, TRAIN)) or str(TEST) in sources:
        raise ValueError('Training sources changed')
    pooled = parent['pooled']
    base = load_student(PREVIOUS, pooled['checkpoint'], pooled['sha256'], pooled['inputs'])
    worker = next(iter(anchors.values())).worker
    episodes = next(iter(anchors.values())).episodes
    extra, logs, origins = [], [], []
    for i, episode in enumerate(episodes):
        if episode.source not in data:
            raise AssertionError('Unexpected training episode')
        for start in (0, 340):
            if start not in episode.priors:
                continue
            anchor = CoverageEnv(episodes, worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=i, frame=start, delay=0))
            for delay in (0, 1):
                run = rollout(anchor, delay, base)
                rows, records = labels(anchor, delay, base, run)
                extra.extend(rows)
                logs.extend(records)
                origins.append(dict(source=episode.source, episode=episode.number, start=start, delay=delay,
                                    end=run['end'], outcome=run['outcome'], labeled=len(rows)))
        print('Training episode', episode.source, episode.number, 'cumulative labels', len(extra), flush=True)
    demos = [r for rows in data.values() for r in rows]
    if not extra:
        raise ValueError('No distinct continuation preferences')
    model, _ = fit(demos + extra, preference_only=len(extra))
    path = out / 'student-continuation.pt'
    torch.save(model.state_dict(), path)
    candidate_hash = digest(path)
    model = load_student(out, path.name, candidate_hash, pooled['inputs'])
    plan = dict(seed=SEED, training_sources=sources, parent_sha256=digest(parent_path),
                baseline_sha256=pooled['sha256'], candidate_sha256=candidate_hash, demos=len(demos),
                extra=len(extra), horizon=HORIZON, lookback=LOOKBACK, test=str(TEST), starts=[0,340], delays=[0,1])
    (out / 'training.json').write_text(json.dumps(dict(origins=origins, labels=logs, before=offline(extra,base),
                                                        after=offline(extra,model)), allow_nan=False))
    (out / 'frozen.json').write_text(json.dumps(plan, indent=2))
    test_hash, cases, skipped = evaluate_capture(plan, sources, worker, dict(baseline=base, continuation=model))
    old = json.loads(Path('runs/hrl-young-budget-third-001/report.json').read_text())
    if test_hash != old['test_sha256'] or skipped != old['skipped']:
        raise AssertionError('Evaluation capture changed')
    for c, ref in zip(cases, old['cases'], strict=True):
        if (c['episode'], c['start'], c['delay'], c['runs']['baseline']['history']) != (
                ref['episode'], ref['start'], ref['delay'], ref['runs']['baseline']['history']):
            raise AssertionError('Evaluation baseline changed')
    (out / 'report.json').write_text(json.dumps(dict(frozen=plan, test_sha256=test_hash, cases=cases,
                                                     skipped=skipped), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
