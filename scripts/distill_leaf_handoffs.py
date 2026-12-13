"""Distill verified alternatives and teacher prefixes, then replay episode-held-out students."""
import argparse
from collections import Counter
from pathlib import Path

import torch

from scripts.audit_leaf_pre_stop import EXPANSION, HANDOFFS, RUN, TeacherAudit, handoff
from scripts.audit_protected_departures import branch
from scripts.audit_sequence_pilot_handoffs import finish, prepare, selected
from scripts.compare_verified_order import CoverageEnv, GeometryOrder, MOTION, fingerprint, load_capture, load_models, load_worker
from scripts.distill_protected_sequence import protection, save
from scripts.evaluate_replay_budget import small_search
from scripts.expand_geometric_departures import digest, read
from scripts.train_budget_first_miss import train


SOURCE = Path('runs/hrl-young-leaf-pre-stop-001')
OUT = Path('runs/hrl-young-leaf-handoff-distillation-001')
ARMS = ('teacher', 'equivalent')


def parent():
    model = load_models()[0]['motion']
    model.load_state_dict(torch.load(RUN/'student.pt', weights_only=True))
    return model


def freeze():
    plan = read(SOURCE/'plan.json')
    summary = read(SOURCE/'summary.json')
    expansion = read(EXPANSION/'plan.json')
    if (plan['ranker'] != digest(RUN/'student.pt') or summary['plan'] != digest(SOURCE/'plan.json')
            or expansion['worker'] != plan['worker'] or expansion['ranker'] != plan['ranker']):
        raise ValueError('Parent or cohort changed')
    files = [MOTION/'labels.json', RUN/'protection.json', SOURCE/'summary.json', SOURCE/'plan.json',
             EXPANSION/'plan.json', EXPANSION/'leaf.json', EXPANSION/'reuse.json', RUN/'student.pt']
    roots = []
    for number in (1, 3):
        path = SOURCE/f'episode-{number}.json'
        if summary['sources'][str(number)] != digest(path):
            raise ValueError('Teacher shard differs')
        files.append(path)
        for index, root in enumerate(read(path)['roots']):
            durations = []
            for duration in HANDOFFS:
                ends = [handoff(t['wide'], duration) for t in root['trials']]
                if all(e['completed'] and e['handed_back'] and e['student_frames'] > 0
                       and e['outcome'] == 'trace_end' for e in ends):
                    durations.append(duration)
            roots.append(dict(episode=number, root=index, duration=max(durations, default=0)))
    OUT.mkdir(exist_ok=False)
    save(OUT/'plan.json', dict(files={str(p):digest(p) for p in files}, roots=roots, arms=ARMS,
         selection='longest shared fixed successful handoff with positive student suffix',
         preferences='strict two-delay Pareto dominance among verified teacher and original pair',
         validation='all 24 leaf/reuse paths; exclude all new labels with held episode fingerprint'))


def checked_plan():
    plan = read(OUT/'plan.json')
    if any(digest(Path(p)) != h for p, h in plan['files'].items()):
        raise ValueError('Frozen file changed')
    return plan


def anchor_at(ep, worker, case):
    anchor = CoverageEnv([ep], worker, verify=True)
    anchor.reset(seed=0, options=dict(episode=0, frame=case['start'], delay=case['delay']))
    return anchor


def collect(number):
    plan = checked_plan()
    teacher = read(SOURCE/'plan.json')
    data = read(SOURCE/f'episode-{number}.json')
    source = Path(teacher['source']['path'])
    if digest(source) != teacher['source']['sha256']:
        raise ValueError('Teacher capture changed')
    ep, = (e for e in load_capture(source, teacher['worker']) if e.number == number)
    if fingerprint(ep) != data['fingerprint']:
        raise ValueError('Episode differs')
    worker, model, cache, rows = load_worker(), parent(), {}, []
    for entry in plan['roots']:
        if entry['episode'] != number or not entry['duration']:
            continue
        index = entry['root']
        root = data['roots'][index]
        case = next(p for p in data['paths'] if p['root'] == index)
        anchor = anchor_at(ep, worker, case)
        for t in root['trials']:
            lag = t['delay']
            env = prepare(anchor, model, None, case['delay'], env_class=TeacherAudit)
            while env.frame < root['frame']:
                if env.step(0)[2]:
                    raise ValueError('Origin unreachable')
            env.fixed_delay = lag
            for s in t['wide']['steps']:
                if env.frame == root['frame'] + entry['duration']:
                    break
                if (env.frame != s['frame'] or env.position.tolist() != s['position']
                        or env.full_ranking != s['ranking'] or selected(env) != s['student']
                        or env.student_input.tolist() != s['features']):
                    raise ValueError('Teacher prefix state differs')
                action = s['action']
                pair = s['ranking'][:2]
                tested = {a:[branch(env, a, d, cache) for d in (0, 1)]
                          for a in dict.fromkeys([*pair, action]) if a in s['verified']}
                if tested[action][lag] != {k:s['handoff'][k] for k in ('end','outcome')}:
                    raise ValueError('Teacher continuation differs')
                values = {a:[(v['outcome'] == 'trace_end', v['end']) for v in arms]
                          for a, arms in tested.items()}
                wins = [[a,b] for a,x in values.items() for b,y in values.items()
                        if x != y and all(i >= j for i,j in zip(x,y, strict=True))]
                rows.append(dict(group=data['fingerprint'], root=index, delay=lag, frame=env.frame,
                                 teacher=action, pair=pair, selected=s['student'], tested=tested, wins=wins,
                                 equivalent=[a for a,v in values.items() if v == values[action]],
                                 legal=[a in s['ranking'] for a in range(9)], features=s['features']))
                env.choices, _ = small_search(env.scene, env.belief, [action], 2)
                if env.step(0)[2] or env.frame != s['after'] or env.history[-1]['request'] != action:
                    raise ValueError('Teacher hold differs')
            if env.frame != root['frame'] + entry['duration']:
                raise ValueError('Incomplete teacher prefix')
            print(number, index, lag, len(rows), flush=True)
    save(OUT/f'labels-{number}.json', dict(plan=digest(OUT/'plan.json'), rows=rows))


def preferences(rows, arm):
    distinct = {}
    for r in rows:
        pairs = r['wins'] if arm == 'equivalent' else [
            (r['teacher'], int(a)) for a in r['tested'] if int(a) != r['teacher']]
        x = torch.tensor(r['features'])
        for a,b in pairs:
            distinct[r['group'], x.numpy().tobytes(), a, b] = x
    if not distinct:
        return None, None
    counts = Counter(k[0] for k in distinct)
    weights = torch.tensor([1 / counts[k[0]] for k in distinct])
    return (torch.stack(list(distinct.values())), torch.tensor([k[2] for k in distinct]),
            torch.tensor([k[3] for k in distinct])), weights / weights.mean()


def train_folds():
    checked_plan()
    rows, files = [], {}
    for number in (1, 3):
        path = OUT/f'labels-{number}.json'
        shard = read(path)
        if shard['plan'] != digest(OUT/'plan.json'):
            raise ValueError('Labels differ from collection plan')
        files[path.name] = digest(path)
        rows.extend(shard['rows'])
    groups = sorted({r['group'] for r in rows})
    retention = [dict(r, imitate=False, group='retention') for r in read(MOTION/'labels.json')]
    old = read(RUN/'protection.json')
    base = parent()
    folds = {}
    for held in [*groups, 'pooled']:
        fit = [r for r in rows if r['group'] != held]
        constraint, _ = protection([r for r in old if r['group'] != held] + fit)
        fold = dict(training_groups=sorted({r['group'] for r in fit}), models={})
        for arm in ARMS:
            pairs, weights = preferences(fit, arm)
            model, _ = train(base, retention, order_pairs=pairs, order_weights=weights, top_two=constraint)
            path = OUT/f'{arm}-{held}.pt'
            if path.exists():
                raise ValueError('Checkpoint exists')
            torch.save(model.state_dict(), path)
            fold['models'][arm] = dict(path=path.name, sha256=digest(path),
                                       distinct_preferences=0 if weights is None else len(weights))
        folds[held] = fold
    save(OUT/'frozen.json', dict(plan=digest(OUT/'plan.json'), labels=files, folds=folds,
         epochs=60, lr=.0004, margin=constraint[-1], retention_rows=len(retention), old_protection=len(old)))


def evaluate(name):
    checked_plan()
    frozen = read(OUT/'frozen.json')
    if frozen['plan'] != digest(OUT/'plan.json'):
        raise ValueError('Evaluation plan differs')
    plan = read(EXPANSION/'plan.json')
    source = plan['sources'][name]
    capture = Path(source['path'])
    if digest(capture) != source['sha256']:
        raise ValueError('Evaluation capture changed')
    archive = read(EXPANSION/f'{name}.json')['episodes']
    worker, base, records = load_worker(), parent(), []
    for ep in load_capture(capture, plan['worker']):
        h = fingerprint(ep)
        group, = (g for g in archive if g['fingerprint'] == h)
        fold_key = h if h in frozen['folds'] else 'pooled'
        fold = frozen['folds'][fold_key]
        if h in fold['training_groups']:
            raise ValueError('Episode in demonstration fold')
        models = dict(parent=base)
        for arm, item in fold['models'].items():
            path = OUT/item['path']
            if digest(path) != item['sha256']:
                raise ValueError('Candidate changed')
            models[arm] = parent()
            models[arm].load_state_dict(torch.load(path, weights_only=True))
        for case in group['paths']:
            anchor = anchor_at(ep, worker, case)
            row = dict(source=name, episode=ep.number, fingerprint=h, fold=fold_key,
                       start=case['start'], delay=case['delay'])
            for arm, model in models.items():
                row[arm] = finish(prepare(anchor, model, None, case['delay'], env_class=GeometryOrder))
            if row['parent'] != case['direct']:
                raise ValueError('Archived full-path control differs')
            records.append(row)
            print(name, ep.number, case['start'], case['delay'], [row[a]['end'] for a in models], flush=True)
    if len(records) != 12 or len({(r['fingerprint'],r['start'],r['delay']) for r in records}) != 12:
        raise ValueError('Incomplete evaluation cohort')
    save(OUT/f'replay-{name}.json', dict(frozen=digest(OUT/'frozen.json'), paths=records))


def summarize():
    rows = []
    for name in ('leaf', 'reuse'):
        shard = read(OUT/f'replay-{name}.json')
        if shard['frozen'] != digest(OUT/'frozen.json'):
            raise ValueError('Replay model mismatch')
        rows.extend(shard['paths'])
    stats = {}
    for name, paths in [('all',rows), ('targets',[r for r in rows if r['fold'] != 'pooled']),
                        ('controls',[r for r in rows if r['fold'] == 'pooled'])]:
        stats[name] = {}
        for arm in ('parent', *ARMS):
            gains = [r[arm]['end'] - r['parent']['end'] for r in paths]
            wins = [r[arm]['outcome'] == 'trace_end' for r in paths]
            previous = [r['parent']['outcome'] == 'trace_end' for r in paths]
            stats[name][arm] = dict(paths=len(paths), complete=sum(wins), frames=sum(r[arm]['frames'] for r in paths),
                rescued=sum(a and not b for a,b in zip(wins,previous)), lost=sum(b and not a for a,b in zip(wins,previous)),
                shorter=sum(d < 0 for d in gains), longer=sum(d > 0 for d in gains), min_delta=min(gains))
    labels = {}
    frozen = read(OUT/'frozen.json')
    for number in (1,3):
        path = OUT/f'labels-{number}.json'
        if frozen['labels'][path.name] != digest(path):
            raise ValueError('Frozen labels changed')
        data = read(path)['rows']
        labels[number] = dict(steps=len(data), multiple_equivalent=sum(len(r['equivalent']) > 1 for r in data),
            strict_preference=sum(bool(r['wins']) for r in data), uncertified=sum(
                len(set([r['teacher'], *r['pair']])) - len(r['tested']) for r in data))
        models = {}
        x = torch.tensor([r['features'] for r in data])
        for arm in ('parent', *ARMS):
            model = parent()
            if arm != 'parent':
                checkpoint = frozen['folds'][data[0]['group']]['models'][arm]
                model.load_state_dict(torch.load(OUT/checkpoint['path'], weights_only=True))
            with torch.inference_mode():
                scores = model(x).tolist()
            pairs = [sorted((a for a,valid in enumerate(r['legal']) if valid),
                            key=lambda a: (-s[a], a))[:2] for s,r in zip(scores,data, strict=True)]
            if arm == 'parent' and pairs != [r['pair'] for r in data]:
                raise ValueError('Offline parent ranks differ')
            models[arm] = dict(teacher_in_pair=sum(r['teacher'] in p for p,r in zip(pairs,data)),
                equivalent_in_pair=sum(bool(set(p) & set(r['equivalent'])) for p,r in zip(pairs,data)),
                strict_wins=sum(s[a] > s[b] for s,r in zip(scores,data) for a,b in r['wins']),
                strict_pairs=sum(len(r['wins']) for r in data), first_pair=pairs[0])
        labels[number]['held_scores'] = models
    save(OUT/'report.json', dict(frozen=digest(OUT/'frozen.json'), labels=labels, cohorts=stats))
    print(labels, stats)


def first_changes():
    """Locate the first actual changed request on each held target path."""
    paths = read(OUT/'replay-leaf.json')
    if paths['frozen'] != digest(OUT/'frozen.json'):
        raise ValueError('Replay differs')
    frozen = read(OUT/'frozen.json')
    source = read(SOURCE/'plan.json')
    base, worker, records = parent(), load_worker(), []
    for ep in load_capture(Path(source['source']['path']), source['worker']):
        h = fingerprint(ep)
        if h not in frozen['folds']:
            continue
        model = parent()
        item = frozen['folds'][h]['models']['equivalent']
        if digest(OUT/item['path']) != item['sha256']:
            raise ValueError('Held model changed')
        model.load_state_dict(torch.load(OUT/item['path'], weights_only=True))
        for case in (p for p in paths['paths'] if p['fingerprint'] == h):
            anchor = anchor_at(ep, worker, case)
            left, right = [prepare(anchor, m, None, case['delay'], env_class=TeacherAudit) for m in (base,model)]
            first = None
            while True:
                if (left.frame != right.frame or left.buffer != right.buffer or left.belief != right.belief
                        or left.student_input.tolist() != right.student_input.tolist()):
                    raise ValueError('Common prefix differs')
                if selected(left) != selected(right):
                    first = dict(frame=left.frame, parent_pair=left.full_ranking[:2], parent_action=selected(left),
                                 student_pair=right.full_ranking[:2], student_action=selected(right))
                    break
                a, b = left.step(0), right.step(0)
                if a[2] or b[2]:
                    if not (a[2] and b[2] and case['parent']['end'] == case['equivalent']['end']):
                        raise ValueError('Matched requests ended differently')
                    break
            records.append(dict(episode=ep.number, start=case['start'], delay=case['delay'], first=first))
    save(OUT/'first-changes.json', dict(replay=digest(OUT/'replay-leaf.json'), paths=records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze','1','3','train','leaf','reuse','summarize','changes'])
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    if stage == 'freeze':
        freeze()
    elif stage == 'train':
        train_folds()
    elif stage in ('leaf', 'reuse'):
        evaluate(stage)
    elif stage == 'summarize':
        summarize()
    elif stage == 'changes':
        first_changes()
    else:
        collect(int(stage))
