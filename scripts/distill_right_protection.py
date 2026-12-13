"""Expand right/idle labels on reuse and protect successful actions before held replay."""
import argparse
from pathlib import Path

import torch

from scripts.audit_protected_departures import branch
from scripts.distill_correction_credit import replay
from scripts.distill_right_swap import (
    OUT, MOTION, RUN, TeacherAudit, anchor_at, digest, endpoint, episodes, fingerprint, load_worker,
    models, order_data, prepare, protection, read, save, selected, train,
)
from scripts.evaluate_replay_budget import small_search


RUN_DIR = Path('runs/hrl-young-right-protection-001')


def collect():
    RUN_DIR.mkdir(exist_ok=False)
    frozen = read(OUT/'frozen.json')
    archive = OUT/'reuse-states.json'
    if digest(archive) != frozen['source']:
        raise ValueError('Source archive changed')
    previous = read(archive)
    rows = list(previous['rows'])
    saved = []
    worker, parent = load_worker(), models()[1]
    for ep in episodes('reuse'):
        h = fingerprint(ep)
        cache = {}
        for c in (p for p in previous['paths'] if p['group'] == h):
            anchor = anchor_at(ep, worker, c)
            env = prepare(anchor, parent, None, c['delay'], env_class=TeacherAudit)
            windows = set()
            while True:
                direction = selected(env)
                bucket = (env.frame-c['start'])//64
                if c['outcome'] == 'trace_end' and direction is not None:
                    saved.append(dict(group=h, teacher=direction, features=env.student_input.tolist(),
                                      legal=[a in env.full_ranking for a in range(9)]))
                if (direction == 0 and bucket not in windows and 3 in env.full_ranking
                        and small_search(env.scene, env.belief, [3], 2)[0]):
                    windows.add(bucket)
                    right = branch(env, 3, c['delay'], cache)
                    rows.append(dict(group=h, start=c['start'], delay=c['delay'], frame=env.frame,
                                     baseline=3, student=0, features=env.student_input.tolist(),
                                     direct=[endpoint(right),endpoint(c)]))
                _, _, done, _, info = env.step(0)
                if done:
                    break
            if (env.frame,info['outcome']) != (c['end'],c['outcome']):
                raise ValueError('Parent path changed')
        print(ep.number,len(rows),len(saved),flush=True)
    save(RUN_DIR/'training.json',dict(rows=rows, protected=saved, source=digest(archive)))


def successful_orders(parent, rows):
    examples = []
    with torch.no_grad():
        scores = parent(torch.tensor([r['features'] for r in rows])).tolist()
    for r,s in zip(rows,scores,strict=True):
        top = sorted((i for i,legal in enumerate(r['legal']) if legal), key=lambda i:(-s[i],i))[:2]
        if set(top) == {0,3} and r['teacher'] == top[0]:
            examples.append(dict(**r, baseline=top[0], student=top[1], direct=[1,0]))
    return order_data(examples,'direct')


def fit():
    data = read(RUN_DIR/'training.json')
    retention = [dict(r,group='retention',imitate=False) for r in read(MOTION/'labels.json')]
    pairs, weights = order_data(data['rows'],'direct')
    previous = read(RUN/'protection.json')
    parent = models()[1]
    checkpoints = {}
    keep, keep_weights = successful_orders(parent,data['protected'])
    for arm in ('expanded','protected','ordered'):
        constraints = previous if arm == 'expanded' else previous+data['protected']
        order, importance = pairs, weights
        if arm == 'ordered':
            order = tuple(torch.cat([a,b]) for a,b in zip(pairs,keep,strict=True))
            total = len(weights)+len(keep_weights)
            importance = torch.cat([weights*total/len(weights),keep_weights*total/len(keep_weights)])
        model, _ = train(parent, retention, order_pairs=order, order_weights=importance, top_two=protection(constraints)[0])
        path = RUN_DIR/f'{arm}.pt'
        if path.exists():
            raise ValueError('Checkpoint exists')
        torch.save(model.state_dict(),path)
        checkpoints[arm] = digest(path)
    save(RUN_DIR/'frozen.json',dict(checkpoints=checkpoints,training=digest(RUN_DIR/'training.json'),
         groups=sorted({r['group'] for r in data['rows']}),unique_pairs=len(weights),active=int((weights>0).sum()),
         order_protection=len(keep_weights)))


def evaluate(name):
    frozen = read(RUN_DIR/'frozen.json')
    nets = dict(parent=models()[1])
    for arm, checksum in frozen['checkpoints'].items():
        path = RUN_DIR/f'{arm}.pt'
        if digest(path) != checksum:
            raise ValueError('Checkpoint differs')
        nets[arm] = models()[1]
        nets[arm].load_state_dict(torch.load(path, weights_only=True))
    worker, rows = load_worker(), []
    controls = read(OUT/'report.json')['paths']
    for ep in episodes(name):
        h = fingerprint(ep)
        if (h in frozen['groups']) != (name == 'reuse'):
            raise ValueError('Incorrect episode split')
        for c in (r for r in controls if r['group'] == h):
            anchor = anchor_at(ep, worker, c)
            row = dict(group=h, episode=ep.number,start=c['start'],delay=c['delay'],single=c['candidate'])
            for arm, model in nets.items():
                row[arm] = replay(anchor, model, c['delay'], {})[0]
            if row['parent'] != c['parent']:
                raise ValueError('Archived control differs')
            rows.append(row)
    if len(rows) != 12:
        raise ValueError('Missing paths')
    stats = {arm:dict(complete=sum(r[arm]['outcome']=='trace_end' for r in rows),
                      frames=sum(r[arm]['frames'] for r in rows)) for arm in ('parent','single',*frozen['checkpoints'])}
    save(RUN_DIR/f'{name}.json',dict(frozen=digest(RUN_DIR/'frozen.json'),paths=rows,stats=stats))
    print(name,stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['collect','fit','reuse','held'])
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    if stage == 'collect':
        collect()
    elif stage == 'fit':
        fit()
    else:
        evaluate(stage)
