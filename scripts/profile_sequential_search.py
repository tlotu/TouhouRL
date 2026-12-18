"""Measure the frozen paired search and conditional fallback on replay states."""
import argparse
from copy import copy

import torch

from scripts.audit_blind_search import (
    CAPTURE, OUT, PLAN, RESULT, anchor_at, digest, fingerprint, load_blind, load_worker,
    policy, prepare, read, run, save, weights,
)
from scripts.balance_pair_supervision import SOURCES, TRAIN, replay_episodes
from scripts.budget_fallback import search_ranked
from scripts.distill_wait_stop import MODEL, fit
from scripts.label_first_right import BASE, CONFIG, FROZEN, TARGETS, fold


REFERENCE = OUT/'search-summary.json'
CHUNKS = (0, 1, 2, 7)
REPEATS = 10


def profiled(models, width, cap=9):
    class Measured(policy(models, 2, 2)):
        chunk = width
        fallback_rank_cap = cap
        snapshots = None

        def _search_pair(self, top, details):
            if self.full_ranking[:2] != top:
                raise ValueError('Changed original shortlist')
            return search_ranked(self.scene, self.belief, self.full_ranking[:self.fallback_rank_cap],
                                 lambda g: self._select(g, details), details, self.chunk)

        def _plan_options(self, obs):
            result = super()._plan_options(obs)
            if self.snapshots is not None and 'fallback' in self.audit[-1]:
                # No gate changes on a rejected pair or singleton. Restore only
                # the history consumed by feature construction and selection.
                state = copy(self)
                state.previous_features = self.previous_input
                state.audit = self.audit[-2:-1]
                state.snapshots = None
                self.snapshots.append((state, obs, self.audit[-1], result[0]))
            return result
    return Measured


def compact(d):
    tested = d.get('fallback', [])
    if d['pair_edges'] > 20 or not 0 <= d['checked']-d['pair_edges'] <= 10*len(tested):
        raise ValueError('Search bound exceeded')
    return {k:d[k] for k in ('frame','checked','pair_edges','ms','pair_ms','extra_ms','fallback') if k in d}


def matched(snapshots):
    rows = []
    for state, obs, original, expected in snapshots:
        times = {w:[] for w in CHUNKS}
        for i in range(REPEATS):
            for w in CHUNKS[i%4:]+CHUNKS[:i%4]:
                env = copy(state)
                env.audit, env.chunk = state.audit.copy(), w
                choices, edges, ms = env._plan_options(obs)
                d = env.audit[-1]
                if (env.full_ranking != state.full_ranking or d['pair_edges'] != original['pair_edges']
                        or (w == 1 and edges != original['checked'])):
                    raise ValueError('Reconstructed decision differs')
                if w == 0:
                    if choices or edges != original['pair_edges']:
                        raise ValueError('Unexpected verified pair')
                elif (d.get('geometry') != original.get('geometry') or
                      [c.route.actions for c in choices] != [c.route.actions for c in expected]):
                    raise ValueError('Batching changed the selected route')
                times[w].append(compact(d))
        rows.append(dict(frame=state.frame, ranking=state.full_ranking,
                         found=bool(expected), trials=times))
    return rows


def measure(ep, case, worker, parent, models, reference, blind):
    anchor = anchor_at(ep, worker, case)
    row = dict(source=ep.source, episode=ep.number, start=case['start'], delay=case['delay'])
    for arm, width in [('base',0), ('sequential',1)]:
        cls = profiled(models, width)
        if width:
            cls.snapshots = []
        env = prepare(anchor, parent, None, case['delay'], env_class=cls)
        result = run(env)
        if result['outcome'] not in ('trace_end','no_verified_route'):
            raise ValueError('Unexpected end')
        if blind:
            if any(reference[arm][k] != v for k,v in result.items()):
                raise ValueError('Previous blind trajectory differs')
        elif not width and any(result[k] != reference['next_safe'][k] for k in ('end','outcome')):
            raise ValueError('Held-out baseline differs')
        row[arm] = dict(**result, samples=[compact(d) for d in env.audit])
    base, seq = row['base'], row['sequential']
    if (seq['actions'][:len(base['actions'])] != base['actions'] or
            [d['pair_edges'] for d in seq['samples'][:base['decisions']]] !=
            [d['checked'] for d in base['samples']]):
        raise ValueError('Original prefix changed')
    if base['outcome'] == 'trace_end' and (seq['end'] != base['end'] or seq['fallback']):
        raise ValueError('Lost completed path')
    row['matched'] = matched(cls.snapshots)
    if len(row['matched']) != len(seq['fallback']):
        raise ValueError('Incomplete fallback timing')
    return row


def training(only=None):
    plan, labels = read(FROZEN), read(MODEL)
    plan['training'] = read(BASE)['training']
    if plan['targets'] != digest(TARGETS) or plan['training'] != digest(TRAIN) or CONFIG != plan['config']:
        raise ValueError('Training archive changed')
    roots = []
    for name, sha in labels['labels'].items():
        path = OUT/name
        if digest(path) != sha:
            raise ValueError('Changed gate labels')
        data = read(path)
        roots.extend(dict(group=data['group'], **r) for r in data['roots'])
    refs = {(r['fingerprint'],r['start'],r['delay']):r for r in labels['checks']}
    if only is not None:
        refs = {k:v for k,v in refs.items() if k[0] in only}
    for name in SOURCES:
        if not any(r['source'] == name for r in refs.values()):
            continue
        for ep, key, cases in replay_episodes(name, plan):
            if only is not None and key not in only:
                continue
            models = dict(proposal=fold(plan,key),
                          student=fit([r for r in roots if r['group'] != key], 'next_safe'))
            for c in cases:
                yield ep, c, models, refs.pop((key,c['start'],c['delay']))
    if refs:
        raise ValueError('Missing training paths')


def previous(models):
    ref = read(REFERENCE)
    if ref['reference'] != digest(RESULT) or read(RESULT)['capture'] != digest(CAPTURE):
        raise ValueError('Previous results changed')
    for ep in load_blind(read(PLAN)):
        if fingerprint(ep) != read(RESULT)['fingerprints'][ep.number-1]:
            raise ValueError('Changed recording')
        for row in ref['paths']:
            if row['episode'] == ep.number:
                yield ep, row, models, row


def main(split, path):
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(1)
    parent, models = weights()
    if read(PLAN)['models'] != models:
        raise ValueError('Frozen models changed')
    worker = load_worker()
    blind = split == 'previous'
    rows = []
    for ep, case, nets, reference in previous(models) if blind else training():
        row = measure(ep, case, worker, parent, nets, reference, blind)
        rows.append(row)
        print(split, len(rows), row['base']['end'], row['sequential']['end'], len(row['matched']), flush=True)
    if len(rows) != (12 if blind else 56):
        raise ValueError('Missing paths')
    save(path, dict(split=split, plan=digest(PLAN), reference=digest(REFERENCE if blind else TRAIN),
                    repeats=REPEATS, paths=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['train','previous'])
    parser.add_argument('--tag', default='001')
    args = parser.parse_args()
    main(args.split, OUT/f'fallback-{args.split}-{args.tag}.json')
