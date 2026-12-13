"""Distill right-versus-idle continuation outcomes into one frozen-size ranker."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from scripts.audit_leaf_regressions import follow_student
from scripts.audit_protected_departures import branch
from scripts.distill_correction_credit import (
    DEST, EXPANSION, LIVE, MOTION, RUN, TeacherAudit, anchor_at, digest, endpoint, fingerprint,
    load_capture, load_models, load_worker, order_data, prepare, prior_model, protection, read,
    save, selected, summarize, train,
)


OUT = Path('runs/hrl-young-right-distillation-001')


def models():
    target, = {r['fingerprint'] for r in read(DEST/'eval-reuse.json')['paths'] if r['episode'] == 3}
    fold = read(DEST/'frozen.json')['folds'][target]
    item = fold['models']['future']
    path = DEST/item['path']
    if digest(path) != item['sha256'] or target in fold['training']:
        raise ValueError('Starting fold differs')
    prior, future = [prior_model(fold['initial']) for _ in range(2)]
    future.load_state_dict(torch.load(path, weights_only=True))
    return prior, future


def episodes(name):
    plan = read(EXPANSION/'plan.json')
    path = LIVE if name == 'held' else Path(plan['sources'][name]['path'])
    expected = (read(DEST/'plan.json')['files'][str(LIVE)] if name == 'held'
                else plan['sources'][name]['sha256'])
    if digest(path) != expected:
        raise ValueError('Capture changed')
    kwargs = dict(budget_student=load_models()[1]['motion']) if name == 'held' else {}
    return load_capture(path, plan['worker'], **kwargs)


def collect(name, *, all_held=False):
    old, future = models()
    worker = load_worker()
    rows, paths = [], []
    for ep in episodes(name):
        h = fingerprint(ep)
        training = name == 'reuse' and ep.number == 3
        if all_held and training:
            continue
        cache = {}
        for start in (0,340):
            for delay in (0,1):
                anchor = anchor_at(ep, worker, dict(start=start, delay=delay))
                envs = [prepare(anchor, m, None, delay, env_class=TeacherAudit) for m in (old,future)]
                visits = []

                def probe(left, right):
                    if (selected(left), selected(right)) == (3,0) and (training or all_held or not visits):
                        result = branch(right, 3, delay, cache)
                        visits.append(dict(frame=right.frame, right=result, features=right.student_input.tolist(),
                                           pair=right.full_ranking[:2]))

                idle = follow_student(*envs, probe)
                paths.append(dict(group=h, episode=ep.number, start=start, delay=delay, **idle))
                for v in visits:
                    rows.append(dict(**v, group=h, start=start, delay=delay, baseline=3, student=0, idle=idle,
                                     direct=[list(endpoint(v['right'])), list(endpoint(idle))], training=training))
        print(name, ep.number, len(rows), flush=True)
    if all_held:
        previous = read(OUT/f'{name}-states.json')
        if paths != [p for p in previous['paths'] if any(v['group'] == p['group'] for v in paths)]:
            raise ValueError('Validation cohort changed')
        for first in previous['rows']:
            if not first['training'] and first not in rows:
                raise ValueError('First intervention differs')
    suffix = 'all-held' if all_held else 'states'
    save(OUT/f'{name}-{suffix}.json', dict(rows=rows, paths=paths))


def validate_orders():
    _, parent = models()
    candidate = models()[1]
    frozen = read(OUT/'frozen.json')
    if digest(OUT/'student.pt') != frozen['checkpoint']:
        raise ValueError('Candidate differs')
    candidate.load_state_dict(torch.load(OUT/'student.pt', weights_only=True))
    results = []
    with torch.inference_mode():
        for name in ('reuse','held'):
            for r in read(OUT/f'{name}-all-held.json')['rows']:
                if r['group'] == frozen['training']:
                    raise ValueError('Training episode in validation')
                x = torch.tensor(r['features'])
                scores = [m(x) for m in (parent,candidate)]
                results.append(dict(source=name, group=r['group'], start=r['start'], delay=r['delay'], frame=r['frame'],
                    gain=r['right']['end']-r['idle']['end'],
                    preferred=int(r['direct'][0]>r['direct'][1])-int(r['direct'][0]<r['direct'][1]),
                    margins=[float(s[3]-s[0]) for s in scores]))
    save(OUT/'held-orders.json', dict(checkpoint=frozen['checkpoint'], results=results))


def fit():
    data = read(OUT/'reuse-states.json')
    rows = [r for r in data['rows'] if r['training']]
    target, = {r['group'] for r in rows}
    # Confirm the first intervention and unchanged continuation on all four source paths.
    for c in read(DEST/'one-swap-reuse.json')['paths']:
        if c['fingerprint'] != target:
            continue
        p, = [p for p in data['paths'] if (p['group'],p['start'],p['delay']) ==
              (target,c['start'],c['delay'])]
        visits = [r for r in rows if (r['start'],r['delay']) == (c['start'],c['delay'])]
        if (endpoint(p) != endpoint(c['future']) or (visits[0]['frame'] if visits else None) != c['trigger']
                or (visits and endpoint(visits[0]['right']) != endpoint(c))):
            raise ValueError('Source control differs')
    retention = [dict(r, group='retention', imitate=False) for r in read(MOTION/'labels.json')]
    pairs, weights = order_data(rows, 'direct')
    model, _ = train(models()[1], retention, order_pairs=pairs, order_weights=weights,
                     top_two=protection(read(RUN/'protection.json'))[0])
    path = OUT/'student.pt'
    if path.exists():
        raise ValueError('Checkpoint exists')
    torch.save(model.state_dict(), path)
    save(OUT/'frozen.json', dict(training=target, source=digest(OUT/'reuse-states.json'),
                                 parent_plan=digest(DEST/'frozen.json'), checkpoint=digest(path),
                                 pairs=len(weights), active=int((weights > 0).sum())))


def distribution(values):
    return dict(n=len(values), p50=float(np.median(values)), p95=float(np.percentile(values,95)))


def evaluate():
    frozen = read(OUT/'frozen.json')
    path = OUT/'student.pt'
    if (digest(path) != frozen['checkpoint'] or digest(DEST/'frozen.json') != frozen['parent_plan']
            or digest(OUT/'reuse-states.json') != frozen['source']):
        raise ValueError('Evaluation inputs changed')
    _, parent = models()
    candidate = models()[1]
    candidate.load_state_dict(torch.load(path, weights_only=True))
    nets = dict(parent=parent, candidate=candidate)
    worker, paths, scores, timings = load_worker(), [], [], {k:[] for k in nets}
    inputs = []
    for name in ('reuse','held'):
        data = read(OUT/f'{name}-states.json')
        for r in data['rows']:
            x = torch.tensor(r['features'])
            with torch.inference_mode():
                margins = {k:float((s[3]-s[0]).item()) for k,m in nets.items() for s in [m(x)]}
            scores.append(dict(group=r['group'], training=r['training'], frame=r['frame'],
                               sign=int(r['direct'][0]>r['direct'][1])-int(r['direct'][0]<r['direct'][1]),
                               margins=margins))
        for ep in episodes(name):
            h = fingerprint(ep)
            for case in (p for p in data['paths'] if p['group'] == h):
                anchor = anchor_at(ep, worker, case)
                record = dict(source=name, **case)
                first = next((r for r in data['rows'] if (r['group'],r['start'],r['delay']) ==
                              (h,case['start'],case['delay'])), None)
                once = first['right'] if first else case
                record['dual'] = dict(end=once['end'], outcome=once['outcome'], frames=once['end']-case['start'])
                index = len(paths)
                for arm in (list(nets) if index % 2 == 0 else list(reversed(nets))):
                    env = prepare(anchor, nets[arm], None, case['delay'], env_class=TeacherAudit)
                    while True:
                        if arm == 'parent' and env.frame % 32 == 0:
                            inputs.append(torch.from_numpy(env.student_input.copy()))
                        _, _, done, _, info = env.step(0)
                        if done:
                            break
                    record[arm] = summarize(dict(start=case['start'], end=env.frame,
                        outcome=info['outcome'], decisions=env.audit))
                    timings[arm].extend(d['ms'] for d in env.audit)
                if endpoint(record['parent']) != endpoint(case):
                    raise ValueError('Natural rollout differs')
                paths.append(record)
    inference = {k:[] for k in nets}
    with torch.inference_mode():
        for m in nets.values():
            for x in inputs[:32]:
                m(x)
        for i,x in enumerate(inputs*3):
            for arm in (list(nets) if i % 2 == 0 else list(reversed(nets))):
                before = perf_counter_ns()
                nets[arm](x)
                inference[arm].append((perf_counter_ns()-before)/1000)
    if len(paths) != 24 or len({p['group'] for p in paths}) != 6:
        raise ValueError('Incomplete cohort')
    totals = {}
    for split, training in [('source',True), ('held',False)]:
        cases = [p for p in paths if (p['group'] == frozen['training']) == training]
        totals[split] = {arm:dict(paths=len(cases), complete=sum(p[arm]['outcome'] == 'trace_end' for p in cases),
                                   frames=sum(p[arm]['frames'] for p in cases)) for arm in ('parent','dual','candidate')}
    save(OUT/'report.json', dict(frozen=digest(OUT/'frozen.json'), paths=paths, scores=scores, totals=totals,
         planner_ms={k:distribution(v) for k,v in timings.items()},
         ranker_us={k:distribution(v) for k,v in inference.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['reuse','held','fit','evaluate','all-reuse','all-held','orders'])
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    if stage == 'fit':
        fit()
    elif stage == 'evaluate':
        evaluate()
    elif stage == 'orders':
        validate_orders()
    elif stage.startswith('all-'):
        collect(stage[4:], all_held=True)
    else:
        OUT.mkdir(exist_ok=True)
        collect(stage)
