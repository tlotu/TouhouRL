"""Hand two fixed wide-teacher prefixes back to the frozen geometric student before archived dead ends."""
import argparse
from collections import Counter
from pathlib import Path

import torch

from scripts.audit_cross_episode_teacher import LEAD, describe
from scripts.audit_departure_stop_recovery import stop_state
from scripts.audit_pre_stop_teacher import CONTROL_FRAMES, HORIZON, WIDTH, inspect_teacher
from scripts.audit_sequence_pilot_handoffs import finish
from scripts.audit_training_escape import fork_env
from scripts.expand_geometric_departures import (
    ContextHarmVeto, CoverageEnv, RUN, digest, fingerprint, load_capture, load_models,
    load_worker, prepare, read, save, signature,
)


EXPANSION = Path('runs/hrl-young-veto-expand-001')
STOPS = EXPANSION/'no-departure-stops.json'
HANDOFFS = (32, 64)


class TeacherAudit(ContextHarmVeto):
    def _rank_scored(self, scores, features, allowed):
        self.student_input = features
        return super()._rank_scored(scores, features, allowed)


def freeze(out):
    plan = read(EXPANSION/'plan.json')
    stops = read(STOPS)
    if stops['plan'] != digest(EXPANSION/'plan.json') or CONTROL_FRAMES != max(HANDOFFS):
        raise ValueError('Cohort or teacher duration changed')
    cases = stops['paths']
    if len(cases) != 8 or {c['source'] for c in cases} != {'leaf'}:
        raise ValueError('Incomplete no-departure cohort')
    out.mkdir(exist_ok=False)
    save(out/'plan.json', dict(stops=digest(STOPS), archive=digest(EXPANSION/'leaf.json'),
                               source=plan['sources']['leaf'], worker=plan['worker'], ranker=plan['ranker'],
                               lead=LEAD, short_path='start at original anchor', handoffs=HANDOFFS,
                               width=WIDTH, horizon=HORIZON, delays=[0, 1], arms=['wide', 'shortlist']))


def evaluate(out, number):
    plan = read(out/'plan.json')
    source = plan['source']
    if (plan['stops'] != digest(STOPS) or plan['ranker'] != digest(RUN/'student.pt')
            or plan['archive'] != digest(EXPANSION/'leaf.json') or source['sha256'] != digest(Path(source['path']))
            or (plan['width'],plan['horizon'],plan['lead'],plan['handoffs']) != (WIDTH,HORIZON,LEAD,list(HANDOFFS))):
        raise ValueError('Frozen inputs changed')
    output = out/f'episode-{number}.json'
    if output.exists():
        raise ValueError('Output exists')
    torch.set_num_threads(1)
    ep, = (e for e in load_capture(Path(source['path']), plan['worker']) if e.number == number)
    group, = (g for g in read(EXPANSION/'leaf.json')['episodes'] if g['episode'] == number)
    h = fingerprint(ep)
    if group['fingerprint'] != h or group['states'] or h != source['episodes'][str(number)]:
        raise ValueError('Original episode changed')
    model = load_models()[0]['motion']
    model.load_state_dict(torch.load(RUN/'student.pt', weights_only=True))
    worker = load_worker()
    roots, indices, paths = [], {}, []
    cases = [c for c in read(STOPS)['paths'] if c['episode'] == number]
    for case in cases:
        start, delay, stop = case['start'], case['delay'], case['stop']
        prior, = (r for r in group['paths'] if (r['start'],r['delay']) == (start,delay))
        anchor = CoverageEnv([ep], worker, verify=True)
        anchor.reset(seed=0, options=dict(episode=0, frame=start, delay=delay))
        env = prepare(anchor, model, None, delay, env_class=TeacherAudit)
        if finish(fork_env(env)) != prior['direct']:
            raise ValueError('Original rollout differs')
        target = max(start, stop['end'] - LEAD)
        while env.frame < target:
            if env.step(0)[2]:
                raise ValueError('Prefix stopped early')
        if env.frame != target or not env.choices:
            raise ValueError('Invalid intervention boundary')
        key = signature(env), env.student_input.tobytes()
        if key not in indices:
            trials = []
            for lag in plan['delays']:
                root = fork_env(env)
                root.fixed_delay = lag
                control = {k:stop[k] for k in ('outcome','end','position')} if lag == delay else None
                arms = {}
                for arm in plan['arms']:
                    arms[arm] = inspect_teacher(root, control, describe_state=describe, shortlist_only=arm=='shortlist')
                    control = arms[arm]['baseline']
                trials.append(dict(delay=lag, **arms))
            indices[key] = len(roots)
            roots.append(dict(frame=target, position=env.position.tolist(), **stop_state(env), trials=trials))
        idx = indices[key]
        native = roots[idx]['trials'][delay]['wide']['baseline']
        if native != {k:stop[k] for k in native}:
            raise ValueError('State merge changed the native rollout')
        paths.append(dict(start=start, delay=delay, stop=stop['end'], lead=stop['end']-target, root=idx))
        print(number,start,delay,target,idx,flush=True)
    if len(paths) != 4:
        raise ValueError('Missing archived path')
    save(output, dict(plan=digest(out/'plan.json'), episode=number, fingerprint=h, end=ep.end, paths=paths, roots=roots))


def handoff(run, duration):
    target = run['start'] + duration
    last = run['baseline']
    counts = Counter()
    first = None
    for step in run['steps']:
        if 'action' not in step:
            break
        action = step['action']
        if action not in step['ranking'][:2]:
            kind = 'outside_pair'
        elif action != step['student']:
            kind = 'changed_selection'
        else:
            kind = 'same'
        counts[kind] += 1
        if first is None and kind != 'same':
            first = dict(frame=step['frame'], kind=kind, action=action, student=step['student'])
        last = step.get('handoff', dict(end=run['teacher_end'], outcome=run['reason']))
        if step['after'] >= target:
            return dict(completed=True, handed_back='handoff' in step, student_frames=last['end']-step['after'],
                        end=last['end'], outcome=last['outcome'],
                        counts=dict(counts), first_difference=first)
    # If the teacher cannot continue, hand back at its last executed hold (or the origin).
    return dict(completed=False, handed_back=False, student_frames=last['end']-run['teacher_end'],
                end=last['end'], outcome=last['outcome'],
                counts=dict(counts), first_difference=first)


def summarize_experiment(out):
    plan_hash = digest(out/'plan.json')
    paths, branches, sources = [], [], {}
    for number in (1,3):
        path = out/f'episode-{number}.json'
        data = read(path)
        if data['plan'] != plan_hash:
            raise ValueError('Teacher plan changed')
        sources[str(number)] = digest(path)
        for i, root in enumerate(data['roots']):
            for t in root['trials']:
                branches.append(dict(episode=number, root=i, delay=t['delay'], frame=root['frame'],
                                     baseline=t['wide']['baseline'],
                                     earliest_success={arm:next((dict(teacher_frames=s['after']-root['frame'],
                                                                      student_frames=data['end']-s['after'])
                                                                 for s in t[arm]['steps']
                                                                 if s.get('handoff',{}).get('outcome') == 'trace_end'), None)
                                                       for arm in ('wide','shortlist')},
                                     **{arm:{str(d):handoff(t[arm],d) for d in HANDOFFS}
                                        for arm in ('wide','shortlist')}))
        for p in data['paths']:
            row, = [r for r in branches if (r['episode'],r['root'],r['delay']) == (number,p['root'],p['delay'])]
            if row['baseline']['end'] != p['stop']:
                raise ValueError('Native endpoint mismatch')
            paths.append(dict(**row, start=p['start'], lead=p['lead']))
    totals = {}
    for group, rows in [('native',paths),('distinct_branches',branches)]:
        totals[group] = {}
        for arm in ('wide','shortlist'):
            for duration in HANDOFFS:
                stats = Counter()
                for r in rows:
                    a = r[arm][str(duration)]
                    stats['trials'] += 1
                    stats['completed'] += a['completed']
                    stats['wins'] += a['outcome'] == 'trace_end'
                    stats['win_after_fixed_handoff'] += a['handed_back'] and a['outcome'] == 'trace_end'
                    stats['teacher_finished'] += a['student_frames'] == 0 and a['outcome'] == 'trace_end'
                    stats['rescued'] += a['outcome'] == 'trace_end' and r['baseline']['outcome'] != 'trace_end'
                    stats['lost'] += a['outcome'] != 'trace_end' and r['baseline']['outcome'] == 'trace_end'
                    delta = a['end'] - r['baseline']['end']
                    stats['frame_gain'] += delta
                    stats['longer'] += delta > 0
                    stats['shorter'] += delta < 0
                    stats.update(a['counts'])
                totals[group][arm+str(duration)] = dict(stats)
    save(out/'summary.json', dict(plan=plan_hash, sources=sources, paths=paths, branches=branches, totals=totals))
    print(totals)


def probe_pairs(out, *, both_partners=False):
    """Try each order of the same pair once, at the wide teacher's first actual disagreement."""
    plan = read(out/'plan.json')
    cohort = read(out/'summary.json')
    source = plan['source']
    if (cohort['plan'] != digest(out/'plan.json') or digest(RUN/'student.pt') != plan['ranker']
            or digest(Path(source['path'])) != source['sha256']):
        raise ValueError('Probe inputs changed')
    torch.set_num_threads(1)
    model = load_models()[0]['motion']
    model.load_state_dict(torch.load(RUN/'student.pt', weights_only=True))
    worker = load_worker()
    rows = []
    for ep in load_capture(Path(source['path']), plan['worker']):
        cases = [c for c in cohort['paths'] if c['episode'] == ep.number]
        if not cases:
            continue
        shard = out/f'episode-{ep.number}.json'
        if digest(shard) != cohort['sources'][str(ep.number)]:
            raise ValueError('Teacher trajectory changed')
        data = read(shard)
        for c in cases:
            t = data['roots'][c['root']]['trials'][c['delay']]['wide']
            s = next(step for step in t['steps'] if 'action' in step and step['action'] != step['student'])
            teacher = s['action']
            anchor = CoverageEnv([ep], worker, verify=True)
            anchor.reset(seed=0, options=dict(episode=0, frame=c['start'], delay=c['delay']))
            root = prepare(anchor, model, None, c['delay'], env_class=TeacherAudit)
            while root.frame < s['frame']:
                if root.step(0)[2]:
                    raise ValueError('Common prefix ended early')
            if (root.position.tolist() != s['position'] or root.full_ranking != s['ranking']
                    or root.student_input.tolist() != s['features']):
                raise ValueError('First disagreement state differs')
            partners = [a for a in root.full_ranking[:2] if a != teacher]
            if not both_partners:
                partners = partners[:1]
            orders = []
            for pair in (p for other in partners for p in ([teacher, other], [other, teacher])):
                env = fork_env(root)
                env.choices, checked = env._search_pair(pair, {})
                if not env.choices or checked > 20:
                    raise ValueError('One-shot pair failed verification')
                selected = env.choices[0].route.actions[0]
                result = finish(env)
                if selected == teacher and result['end'] != s['handoff']['end']:
                    raise ValueError('Teacher one-hold control differs')
                orders.append(dict(pair=pair, selected=selected, checked=checked, end=result['end'], outcome=result['outcome']))
            rows.append(dict(episode=ep.number, start=c['start'], delay=c['delay'], frame=root.frame,
                             original=root.full_ranking[:2], student=s['student'], teacher=teacher, orders=orders))
    filename = 'one-shot-all-partners.json' if both_partners else 'one-shot-pairs.json'
    save(out/filename, dict(summary=digest(out/'summary.json'), paths=rows))
    for r in rows:
        print(r['episode'],r['start'],r['delay'],r['frame'],[(o['selected'],o['end']) for o in r['orders']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze','1','3','summarize','pairs','all-partners'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'freeze':
        freeze(args.output)
    elif args.stage == 'summarize':
        summarize_experiment(args.output)
    elif args.stage in ('pairs','all-partners'):
        probe_pairs(args.output, both_partners=args.stage == 'all-partners')
    else:
        evaluate(args.output, int(args.stage))


if __name__ == '__main__':
    main()
