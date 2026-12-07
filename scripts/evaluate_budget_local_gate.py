"""Select a frozen top-two reranking gate on training captures only."""
import argparse
import json
from pathlib import Path

import torch

from agent.replay_hrl import ReplayWorker
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_budget_third_capture import evaluate_capture
from scripts.train_budget_ranker import rollout
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, TEST, TRAIN, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


SOURCE = Path('runs/hrl-young-budget-continuation-001')
GATES = {'any': (None, 0.), 'close': (1., 0.), 'narrow': (.5, 0.), 'strong': (1., 1.)}


def reorder(top, base, continuation, max_gap, min_gain):
    if len(top) != 2:
        return top
    first, second = top
    if max_gap is not None and base[first] - base[second] > max_gap:
        return top
    return top[::-1] if continuation[second] - continuation[first] > min_gain else top


class LocalRanker:
    def __init__(self, base, continuation, max_gap, min_gain):
        self.base, self.continuation = base, continuation
        self.max_gap, self.min_gain = max_gap, min_gain

    def rank_two(self, x, allowed):
        scores = self.base(x).numpy()
        top = sorted(allowed, key=lambda a: (-scores[a], a))[:2]
        result = top
        if len(top) == 2 and (self.max_gap is None or scores[top[0]] - scores[top[1]] <= self.max_gap):
            result = reorder(top, scores, self.continuation(x).numpy(), self.max_gap, self.min_gain)
        return result, dict(base_top=top, swapped=top != result)


def summarize(cases, name):
    rescued = lost = frames = swaps = reached = 0
    for c in cases:
        before, after = c['runs']['baseline'], c['runs'][name]
        old_end, new_end = (r['outcome'] == 'trace_end' for r in (before, after))
        rescued += new_end and not old_end
        lost += old_end and not new_end
        reached += new_end
        frames += after['end'] - before['end']
        for row in after['decisions']:
            if set(row['shortlist']) != set(row.get('base_top', row['shortlist'])) or row['checked'] > 20:
                raise AssertionError('Reranker changed membership or exceeded budget')
            swaps += row.get('swapped', False)
    return dict(rescued=rescued, lost=lost, reached=reached, frame_gain=frames, swaps=swaps)


def order(stats):
    return -stats['lost'], stats['rescued'], stats['frame_gain'], -stats['swaps']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    frozen = json.loads((SOURCE / 'frozen.json').read_text())
    sources = frozen['training_sources']
    if str(TEST) in sources or any(digest(Path(p)) != expected for p, expected in sources.items()):
        raise ValueError('Training sources changed')
    parent = json.loads((PREVIOUS / 'report.json').read_text())['pooled']
    base = load_student(PREVIOUS, parent['checkpoint'], frozen['baseline_sha256'], parent['inputs'])
    continuation = load_student(SOURCE, 'student-continuation.pt', frozen['candidate_sha256'], parent['inputs'])
    gates = {n: LocalRanker(base, continuation, *params) for n, params in GATES.items()}
    expected_train = json.loads((SOURCE / 'training.json').read_text())['origins']
    expected = {(r['source'], r['episode'], r['start'], r['delay']):r for r in expected_train}
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE, device='cpu')
    worker = ReplayWorker(backend.action_logits, prune_failed=True)
    episodes = [ep for path in TRAIN for ep in load_capture(path, sources[str(BASE)])]
    cases = []
    for i, episode in enumerate(episodes):
        for start in frozen['starts']:
            if start not in episode.priors:
                continue
            env = CoverageEnv(episodes, worker, verify=True)
            env.reset(seed=0, options=dict(episode=i, frame=start, delay=0))
            for delay in frozen['delays']:
                runs = {n: rollout(env, delay, model) for n, model in {'baseline':base, **gates}.items()}
                prior = expected[episode.source, episode.number, start, delay]
                if any(runs['baseline'][k] != prior[k] for k in ('end', 'outcome')):
                    raise AssertionError('Training baseline drift')
                cases.append(dict(source=episode.source, episode=episode.number, start=start, delay=delay, runs=runs))
        print('Training episode completed', episode.source, episode.number, flush=True)
    if len(cases) != len(expected):
        raise AssertionError('Incomplete training comparison')
    stats = {n:summarize(cases,n) for n in ('baseline', *GATES)}
    challenger = max(GATES, key=lambda n: order(stats[n]))
    choice = challenger if order(stats[challenger]) > order(stats['baseline']) else 'baseline'
    plan = dict(starts=frozen['starts'], delays=frozen['delays'], gates=GATES, stats=stats, challenger=challenger,
                training_choice=choice, baseline_sha256=frozen['baseline_sha256'],
                continuation_sha256=frozen['candidate_sha256'], source_sha256=digest(SOURCE/'frozen.json'),
                priority=['fewest_lost','most_rescued','largest_frame_gain','fewest_swaps'])
    (out/'training.json').write_text(json.dumps(cases, allow_nan=False))
    (out/'frozen.json').write_text(json.dumps(plan,indent=2))
    print('Frozen', choice, challenger, stats, flush=True)
    test_hash, cases, skipped = evaluate_capture(plan, sources, worker, dict(baseline=base, local=gates[challenger]))
    previous = json.loads((SOURCE/'report.json').read_text())
    if test_hash != previous['test_sha256'] or skipped != previous['skipped']:
        raise AssertionError('Test set changed')
    for c, old in zip(cases, previous['cases'], strict=True):
        if (c['episode'], c['start'], c['delay'], c['runs']['baseline']['history']) != (
                old['episode'], old['start'], old['delay'], old['runs']['baseline']['history']):
            raise AssertionError('Test baseline drift')
    result = {s:summarize([c for c in cases if c['start']==s],'local') for s in plan['starts']}
    (out/'report.json').write_text(json.dumps(dict(frozen=plan, test_sha256=test_hash, summary=result,
                                                   skipped=skipped, cases=cases), allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
