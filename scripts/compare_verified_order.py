"""Compare learned ordering with conservative selection using the same verified routes."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from scripts.audit_budget_capture_ties import fingerprint
from scripts.audit_budget_extended_ties import run_direction
from scripts.compare_motion_shadow import MOTION, load_models
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_first_miss import SPLIT, load_worker
from scripts.train_budget_motion_delta import TemporalStudentEnv
from scripts.train_budget_ranker import CoverageEnv, rollout
from scripts.train_replay_hrl import TEST, digest, load_capture
from scripts.train_replay_mixed_windows import restore


FRESH = Path('runs/laser-budget-motion-live-001.jsonl')
FRESH_REPORT = Path('runs/hrl-young-motion-fresh-comparison-001.json')
PRIOR_SHADOW = Path('runs/laser-budget-student-live-001.jsonl')


def safer_choice(geometry):
    first = next(iter(geometry))
    if len(geometry) == 2:
        second = next(reversed(geometry))
        gap, ttc = geometry[first]
        gap2, ttc2 = geometry[second]
        if gap2 >= gap and ttc2 >= ttc and (gap2 > gap or ttc2 > ttc):
            return second
    return first


class GeometryAudit(TemporalStudentEnv):
    rerank = False

    def _select(self, geometry, details):
        first = next(iter(geometry))
        proposed = safer_choice(geometry)
        details.update(geometry=geometry, first=first, proposed=proposed)
        return proposed if self.rerank else first

    def _search_pair(self, top, details):
        return small_search(self.scene, self.belief, top, 2,
                            select_verified=lambda geometry: self._select(geometry, details))


class GeometryOrder(GeometryAudit):
    rerank = True


class MovementOrder(GeometryOrder):
    def _select(self, geometry, details):
        proposed = super()._select(geometry, details)
        if 0 in geometry:
            details['unrestricted'] = proposed
            details['proposed'] = details['first']
        return details['proposed']


def switch_kind(first, second):
    if first == 0:
        return 'stationary_to_move'
    return 'move_to_stationary' if second == 0 else 'move_to_move'


def training_probes(decisions, sampled, movement_only):
    for d in decisions:
        if len(d.get('geometry', {})) != 2:
            continue
        if movement_only:
            if d['proposed'] == d['first']:
                continue
            kind = switch_kind(d['first'], d['proposed'])
        else:
            if set(d['geometry']) != {5, 6}:
                continue
            kind = 'down_and_down_left'
        if kind not in sampled:
            sampled.add(kind)
            yield kind, d


def summarize(run):
    counts = Counter()
    for d in run['decisions']:
        if len(d['shortlist']) > 2 or d['checked'] > 20:
            raise ValueError('Search exceeded the original budget')
        if len(d.get('geometry', {})) == 2:
            counts['both_verified'] += 1
            counts['prefer_second'] += int(d['proposed'] != d['first'])
        if d.get('unrestricted') is not None and d['unrestricted'] != d['proposed']:
            counts[switch_kind(d['first'], d['unrestricted']) + '_vetoes'] += 1
    return dict(end=run['end'], outcome=run['outcome'], frames=run['end'] - run['start'],
                decisions=len(run['decisions']), **counts)


def probe(anchor, model, delay, decision):
    env, _ = restore(anchor, duration=None)
    env.__class__ = GeometryAudit
    env.fixed_delay, env.model, env.audit = delay, model, []
    env._prepare()
    while env.frame < decision['frame']:
        if env.step(0)[2]:
            raise ValueError('Selected training decision was not reached')
    actual = env.audit[-1]
    if env.frame != decision['frame'] or actual['geometry'] != decision['geometry'] or actual['first'] != decision['first']:
        raise ValueError('Baseline pair could not be reproduced')
    trials = {a: [run_direction(env, a, d, env.episode.end - env.frame) for d in (0, 1)]
              for a in actual['geometry']}
    if any(t is None for values in trials.values() for t in values):
        raise ValueError('Verified action failed the identical hold')
    return dict(frame=env.frame, shortlist=actual['shortlist'], geometry=actual['geometry'],
                first=actual['first'], proposed=actual['proposed'], trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=['training', 'development', 'archive', 'fresh'])
    parser.add_argument('--movement-only', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    models, hashes = load_models()
    model = models['motion']
    plan = json.loads((MOTION / 'frozen.json').read_text())
    if digest(SPLIT) != plan['split']:
        raise ValueError('Training split changed')
    split = json.loads(SPLIT.read_text())
    sources = split['sources']
    reference = {}
    if args.group == 'fresh':
        recent = json.loads(FRESH_REPORT.read_text())
        if recent['checkpoints'] != hashes:
            raise ValueError('Fresh reference changed')
        sources = {str(FRESH): recent['capture']}
        reference = {(str(FRESH), c['episode'], c['start'], c['delay']): c['motion'] for c in recent['cases']}
    elif args.group in ('development', 'archive'):
        prior = json.loads((MOTION / 'evaluation.json').read_text())
        groups = ['development'] if args.group == 'development' else ['input_profile', 'live']
        reference = {(c['source'], c['episode'], c['start'], c['delay']): c['candidate'] for c in prior['cases']
                     if c['group'] in groups}
        if args.group == 'archive':
            sources = {str(p): prior['sources'][str(p)] for p in (TEST, PRIOR_SHADOW)}
    wanted = {(r['source'], r['episode']) for r in split['splits']
              if r['split'] == ('training' if args.group == 'training' else 'validation')}
    worker = load_worker()
    unrestricted = {}
    comparison_hash = None
    if args.movement_only:
        path = Path(f'runs/hrl-young-verified-order-{args.group}-001.json')
        prior = json.loads(path.read_text())
        if (prior['model'] != hashes['motion'] or prior['sources'] != sources
                or prior['rule'] != 'pareto_gap_stationary_ttc_stable_ties'):
            raise ValueError('Unrestricted comparison differs')
        unrestricted = {(c['source'], c['episode'], c['start'], c['delay']): c for c in prior['cases']}
        comparison_hash = digest(path)
    rows, probes, skipped, ids = [], [], [], set()
    for source, checksum in sources.items():
        path = Path(source)
        if digest(path) != checksum:
            raise ValueError('Capture changed')
        kwargs = dict(budget_student=hashes['motion']) if args.group == 'fresh' else dict(cached_shadow=True)
        if args.group == 'archive':
            kwargs = dict(budget_student=hashes['original']) if path == PRIOR_SHADOW else {}
        for ep in load_capture(path, plan['worker'], **kwargs):
            if args.group in ('training', 'development') and (source, ep.number) not in wanted:
                continue
            ident = fingerprint(ep)
            if ident in ids or (ident in plan['train_hashes']) != (args.group == 'training'):
                raise ValueError('Episode split mismatch')
            ids.add(ident)
            sampled = set()
            for start in plan['eval_starts']:
                if start not in ep.priors:
                    skipped.append([source, ep.number, start])
                    continue
                for delay in plan['eval_delays']:
                    anchor = CoverageEnv([ep], worker, verify=True)
                    anchor.reset(seed=0, options=dict(episode=0, frame=start, delay=delay))
                    origin = dict(source=source, episode=ep.number, start=start, delay=delay)
                    base = rollout(anchor, delay, model, env_class=GeometryAudit)
                    variant = rollout(anchor, delay, model, env_class=MovementOrder if args.movement_only else GeometryOrder)
                    b, v = summarize(base), summarize(variant)
                    if reference:
                        ref = reference[source, ep.number, start, delay]
                        if any(b[k] != ref[k] for k in ('end', 'outcome')):
                            raise ValueError('Frozen baseline differs')
                    rows.append(dict(**origin, baseline=b, geometry=v))
                    if args.movement_only:
                        old = unrestricted[source, ep.number, start, delay]
                        if old['baseline'] != b:
                            raise ValueError('Archived student path summary differs')
                        rows[-1]['unrestricted'] = old['geometry']
                        first_veto = next((d for d in variant['decisions'] if d.get('unrestricted', d.get('proposed'))
                                           != d.get('proposed')), None)
                        if first_veto:
                            rows[-1]['first_veto'] = {k: first_veto[k] for k in ('frame', 'first', 'unrestricted', 'geometry')}
                        elif any(old['geometry'][k] != v[k] for k in ('end', 'outcome')):
                            raise ValueError('Outcome changed without any change in selection')
                    if args.group == 'training':
                        for kind, hit in training_probes(base['decisions'], sampled, args.movement_only):
                            detail = probe(anchor, model, delay, hit)
                            t = detail['trials'][detail['first']][delay]
                            if (detail['frame'] + t['frames'], t['outcome']) != (b['end'], b['outcome']):
                                raise ValueError('Single-hold baseline differs')
                            probes.append(dict(**origin, kind=kind, **detail))
                    if args.group == 'fresh' and (ep.number, start, delay) == (3, 0, 1):
                        d = next(d for d in base['decisions'] if d['frame'] == 328)
                        rows[-1]['at_328_on_baseline'] = d
            print(path.stem, ep.number, len(rows), flush=True)
    if (reference and len(rows) != len(reference)) or (unrestricted and len(rows) != len(unrestricted)):
        raise ValueError('Missing reference cases')
    with args.output.open('x') as stream:
        json.dump(dict(group=args.group, model=hashes['motion'], unrestricted_report=comparison_hash,
                       rule='movement_only_pareto' if args.movement_only else 'pareto_gap_stationary_ttc_stable_ties',
                       sources=sources, episodes=sorted(ids), skipped=skipped, cases=rows, probes=probes),
                  stream, allow_nan=False, indent=2)


if __name__ == '__main__':
    main()
