"""Train a two-proposal ranker on verified branches from training captures."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from agent.replay_hrl import HOLD, rebase
from agent.short_planner import VECTORS
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_groups import make_row, short_set
from scripts.train_budget_ranker import FULL, GRID, REFERENCE, SEED, StudentEnv, fit, offline, rollout, teacher_data
from scripts.train_replay_hrl import digest
from scripts.train_replay_mixed_windows import restore


def choose_roots(verified, original):
    if original not in verified or len(verified) < 2:
        return []
    chosen = [original]
    while len(chosen) < min(3, len(verified)):
        remaining = set(verified) - set(chosen)
        action = max(remaining, key=lambda a: (min(np.linalg.norm(VECTORS[a] - VECTORS[b])
                                                   for b in chosen), -a))
        chosen.append(action)
    return chosen


def branch(origin, delay, action, base):
    env, _ = restore(origin, duration=5 * HOLD)
    env.__class__ = StudentEnv
    env.fixed_delay, env.model, env.audit = delay, base, []
    env.choices, _ = small_search(env.scene, env.belief, [action], 2)
    if not env.choices:
        raise AssertionError('Unverified forced root')
    rows, log = [], []
    while True:
        _, _, done, _, info = env.step(0)
        if done:
            break
        obs = rebase(env.episode.samples[env.frame].observation, env.position)
        valid = short_set(env, obs)
        top = env.audit[-1]['shortlist']
        if bool(set(valid).intersection(top)) != bool(env.choices):
            raise AssertionError('All-direction label disagrees with student search')
        log.append(dict(frame=env.frame, position=env.position.tolist(), belief=[asdict(q) for q in env.belief],
                        top=top, valid=valid))
        if valid:
            rows.append(make_row(env, obs, dict.fromkeys(valid, 1.)))
    return rows, dict(action=action, delay=delay, start=origin.frame, end=env.frame,
                      outcome=info['outcome'], history=info['history'], labels=log)


def harvest(anchor, case, base):
    teacher, _ = restore(anchor, duration=None)
    teacher.fixed_delay = 0
    # Sample the trajectory regularly and include pre-contraction decisions.
    events = {e['frame'] - HOLD for e in case['controller']['events']}
    originals, expanded, logs = [], [], []
    for h in case['controller']['history']:
        if teacher.frame != h['frame'] or not np.array_equal(teacher.position, h['start']):
            raise AssertionError('Teacher prefix changed')
        if (teacher.frame - anchor.frame) % 32 == 0 or teacher.frame in events:
            obs = rebase(teacher.episode.samples[teacher.frame].observation, teacher.position)
            wide = {c.route.actions[0] for c in teacher.choices}
            actions = choose_roots(wide.intersection(short_set(teacher, obs)), h['request'])
            for delay in (0, 1):
                for action in actions:
                    rows, log = branch(teacher, delay, action, base)
                    if action == actions[0]:
                        originals.extend(rows)
                    expanded.extend(rows)
                    logs.append(dict(original=h['request'], root_position=h['start'], **log))
        teacher.step(h['option'])
    return originals, expanded, logs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    parent = json.loads((PREVIOUS / 'report.json').read_text())
    sources, anchors, data, _ = teacher_data()
    sources.update({str(p): digest(p) for p in (REFERENCE, FULL, GRID)})
    if sources != parent['sources']:
        raise ValueError('Teacher inputs changed')
    report = dict(seed=SEED, sources=sources, parent_sha256=digest(PREVIOUS / 'report.json'), folds=[])
    cases = json.loads(REFERENCE.read_text())['cases']
    for old in parent['folds']:
        held = old['held']
        train, = old['train_sources']
        if held == train or set(data) != {held, train}:
            raise AssertionError('Fold mismatch')
        anchor, = [a for (s, _), a in anchors.items() if s == train]
        test, = [a for (s, _), a in anchors.items() if s == held]
        case, = [c for c in cases if c['controller']['source'] == train and c['controller']['episode'] ==
                 anchor.episode.number and c['policy'] == 'old' and c['delay'] == 0]
        base = load_student(PREVIOUS, old['checkpoint'], old['sha256'], parent['pooled']['inputs'])
        originals, expanded, logs = harvest(anchor, case, base)
        if not originals or len(expanded) <= len(originals):
            raise AssertionError('Insufficient branch coverage')
        indices = np.random.default_rng(SEED).choice(len(expanded), len(originals), replace=False)
        fold = dict(held=held, train_sources=[train], branches=logs, variants={})
        for name, extra in [('baseline', []), ('original', originals),
                            ('matched', [expanded[i] for i in sorted(indices)]), ('expanded', expanded)]:
            model = base
            if extra:
                rows = data[train]
                model, _ = fit(rows + extra, [1.] * len(rows) + [1.] * len(extra))
                path = out / (name + '-' + old['checkpoint'])
                torch.save(model.state_dict(), path)
                model = load_student(out, path.name, digest(path), parent['pooled']['inputs'])
            runs = [rollout(test, delay, model) for delay in (0, 1)]
            if name == 'baseline':
                ref = [r for r in old['rollouts'] if r['controller'] == 'student']
                if any((a['history'], a['end']) != (b['history'], b['end']) for a,b in zip(runs, ref, strict=True)):
                    raise AssertionError('Student baseline drift')
            if any(d['checked'] > 20 or len(d['shortlist']) > 2 for r in runs for d in r['decisions']):
                raise AssertionError('Search budget exceeded')
            fold['variants'][name] = dict(extra=len(extra), unique=len({r[0].tobytes() for r in extra}),
                                          sha256=digest(path) if extra else old['sha256'],
                                          teacher=offline(data[held], model), rollouts=runs)
            print(held, name, len(extra), [r['end'] for r in runs], flush=True)
        report['folds'].append(fold)
        (out / 'progress.json').write_text(json.dumps(report, allow_nan=False))
    (out / 'report.json').write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
