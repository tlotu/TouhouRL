"""Fine-tune only right and idle scores and measure shortlist retention on matched states."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import torch

from agent.budget_ranker import RightIdleRanker
from scripts.audit_sequence_pilot_handoffs import advance, match_state, selected
from scripts.distill_correction_credit import replay
from scripts.distill_right_protection import RUN_DIR
from scripts.distill_right_swap import (
    MOTION, RUN, TeacherAudit, anchor_at, digest, distribution, episodes, fingerprint, load_worker, models,
    order_data, prepare, protection, read, save, summarize, train,
)


OUT = Path('runs/hrl-young-right-idle-scores-001')
OTHER = [1,2,4,5,6,7,8]


def fit():
    path = RUN_DIR/'training.json'
    previous = read(RUN_DIR/'frozen.json')
    if previous['training'] != digest(path):
        raise ValueError('Training data changed')
    data = read(path)
    pairs, weights = order_data(data['rows'], 'direct')
    retention = [dict(r, group='retention', imitate=False) for r in read(MOTION/'labels.json')]
    base = models()[1]
    model = RightIdleRanker(base)
    fitted, _ = train(model, retention, order_pairs=pairs, order_weights=weights,
                      top_two=protection(read(RUN/'protection.json'))[0])
    if any(not torch.equal(t, fitted.base.state_dict()[k]) for k,t in base.state_dict().items()):
        raise ValueError('Frozen base changed')
    OUT.mkdir(exist_ok=False)
    ckpt = OUT/'student.pt'
    torch.save(fitted.state_dict(), ckpt)
    with torch.no_grad():
        x, winner, other = pairs
        i = torch.arange(len(weights))
        accuracy = {name:int(((m(x)[i,winner] > m(x)[i,other]) & (weights > 0)).sum())
                    for name,m in [('parent',base),('adjusted',fitted)]}
    save(OUT/'frozen.json', dict(previous=digest(RUN_DIR/'frozen.json'), checkpoint=digest(ckpt),
        trainable=sum(p.numel() for p in fitted.parameters() if p.requires_grad), training_pairs=len(weights),
        active=int((weights>0).sum()), correct=accuracy, groups=previous['groups'],
        arms=['adjusted','preserved'], preservation='swap original scores only when both exceed every other score'))


def load_nets():
    plan = read(OUT/'frozen.json')
    path = OUT/'student.pt'
    if digest(path) != plan['checkpoint'] or digest(RUN_DIR/'frozen.json') != plan['previous']:
        raise ValueError('Frozen weights changed')
    nets = dict(parent=models()[1])
    for arm in plan['arms']:
        model = RightIdleRanker(models()[1], preserve_pair=arm == 'preserved')
        model.load_state_dict(torch.load(path,weights_only=True))
        nets[arm] = model.eval()
    return nets


def audit(anchor, delay, nets, ref):
    env = prepare(anchor, nets['parent'], None, delay, env_class=TeacherAudit)
    counts = {k:Counter() for k in nets if k != 'parent'}
    focal = None
    with torch.inference_mode():
        while True:
            x = torch.from_numpy(env.student_input)
            scores = nets['parent'](x)
            parent_pair = env.full_ranking[:2]
            action = selected(env)
            pairs = {}
            for arm, stats in counts.items():
                s = nets[arm](x)
                if not torch.equal(scores[OTHER], s[OTHER]):
                    raise ValueError('Non-target score differs')
                pair = sorted(env.full_ranking, key=lambda a:(-s[a].item(),a))[:2]
                pairs[arm] = pair
                stats['states'] += 1
                stats['same_pair'] += set(pair) == set(parent_pair)
                stats['same_order'] += pair == parent_pair
                stats['executed'] += action is not None
                stats['kept_executed'] += action is not None and action in pair
                stats['lost_non_target'] += len((set(parent_pair)-set(pair)) & set(OTHER))
                if arm == 'preserved' and set(pair) != set(parent_pair):
                    raise ValueError('Protected shortlist changed')
            if env.frame == 296:
                focal = dict(parent=parent_pair, action=action, **pairs)
            _, _, done, _, info = env.step(0)
            if done:
                break
    actual = summarize(dict(start=env.start,end=env.frame,outcome=info['outcome'],decisions=env.audit))
    if actual != ref:
        raise ValueError('Parent rollout changed')
    return counts, focal


def evaluate(name):
    plan = read(OUT/'frozen.json')
    source = RUN_DIR/f'{name}.json'
    previous = read(source)
    if previous['frozen'] != plan['previous']:
        raise ValueError('Evaluation archive changed')
    worker, nets, rows = load_worker(),load_nets(),[]
    for ep in episodes(name):
        h = fingerprint(ep)
        if (name == 'reuse') != (h in plan['groups']):
            raise ValueError('Invalid episode split')
        for c in (r for r in previous['paths'] if r['group'] == h):
            anchor = anchor_at(ep,worker,c)
            counts,focal = audit(anchor,c['delay'],nets,c['parent'])
            row = dict(**c, counts=counts, matched_frame_296=focal)
            for arm in plan['arms']:
                row[arm] = replay(anchor,nets[arm],c['delay'],{})[0]
            rows.append(row)
        print(name,ep.number,len(rows),flush=True)
    if len(rows) != 12:
        raise ValueError('Incomplete evaluation')
    save(OUT/f'{name}.json',dict(checkpoint=plan['checkpoint'],archive=digest(source),paths=rows))


def report():
    nets = load_nets()
    inputs = [torch.tensor(r['features']) for r in read(RUN_DIR/'training.json')['rows']]
    times = {k:[] for k in nets}
    with torch.inference_mode():
        for model in nets.values():
            for x in inputs[:30]:
                model(x)
        arms = list(nets)
        for i,x in enumerate(inputs*9):
            start = i % len(arms)
            for arm in arms[start:]+arms[:start]:
                before = perf_counter_ns()
                nets[arm](x)
                times[arm].append((perf_counter_ns()-before)/1000)
    totals = {}
    for name in ('reuse','held'):
        shard = read(OUT/f'{name}.json')
        if shard['checkpoint'] != digest(OUT/'student.pt'):
            raise ValueError('Different candidate evaluated')
        rows = shard['paths']
        totals[name] = {}
        for arm in ('parent','expanded','adjusted','preserved'):
            counts = Counter()
            for r in rows:
                counts.update(r['counts'].get(arm,{}))
            totals[name][arm] = dict(complete=sum(r[arm]['outcome']=='trace_end' for r in rows),
                frames=sum(r[arm]['frames'] for r in rows),matched=counts)
    save(OUT/'report.json',dict(frozen=digest(OUT/'frozen.json'),totals=totals,
                                ranker_us={k:distribution(v) for k,v in times.items()}))
    print(totals)


def first_changes():
    nets = load_nets()
    worker, changes = load_worker(), []
    for name in ('reuse','held'):
        ep, = (ep for ep in episodes(name) if ep.number == 3)
        controls = read(OUT/f'{name}.json')['paths']
        for c in (r for r in controls if r['group'] == fingerprint(ep) and r['start'] == 0):
            anchor = anchor_at(ep,worker,c)
            for arm in ('adjusted','preserved'):
                left,right = [prepare(anchor,nets[k],None,c['delay'],env_class=TeacherAudit) for k in ('parent',arm)]
                first = None
                while True:
                    match_state(left,right)
                    a,b = selected(left),selected(right)
                    if a != b:
                        first = dict(frame=left.frame,parent_pair=left.full_ranking[:2],new_pair=right.full_ranking[:2],
                                     parent_action=a,new_action=b)
                        break
                    if a is None:
                        break
                    reason = advance(left,a)
                    if advance(right,b) != reason:
                        raise ValueError('Common hold changed state')
                    if reason:
                        break
                if first is None and c['parent']['end'] != c[arm]['end']:
                    raise ValueError('Different endpoint without action divergence')
                changes.append(dict(source=name,episode=ep.number,delay=c['delay'],arm=arm,first=first))
    save(OUT/'first-changes.json',dict(frozen=digest(OUT/'frozen.json'),changes=changes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['fit','reuse','held','report','changes'])
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    if stage == 'fit':
        fit()
    elif stage == 'report':
        report()
    elif stage == 'changes':
        first_changes()
    else:
        evaluate(stage)
