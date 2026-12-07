"""Fine-tune a fixed-budget student on episode-disjoint rescue labels."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from agent.boundary_control import feasible_actions
from agent.budget_ranker import direction_features
from agent.direction_buffer import DirectionBuffer
from agent.replay_hrl import HOLD, ReplayWorker, rebase
from scripts.correct_budget_ranker import PREVIOUS, load_student, trajectory_states
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_ranker import mask, rollout
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


def tensors(rows):
    return tuple(torch.as_tensor(np.stack(col)) for col in zip(*rows))


def collect(split, data, baseline, episodes, worker, original, fallback_events=None, fallback_sets=None):
    stops, controls, seen = [], [], set()
    for s in data['stops']:
        if s['split'] != split or not s['trials']:
            continue
        state = s['state']
        ep = episodes[s['source']][s['episode']]
        sample = ep.samples[state['frame']]
        position = np.asarray(state['position'])
        obs = rebase(sample.observation,position)
        belief = frozenset(DirectionBuffer(a,b,tuple(c)) for a,b,c in state['belief'])
        x = direction_features(replace(sample.scene,player=tuple(position)),obs,belief,worker.logits(obs))
        legal = mask(feasible_actions(obs,HOLD))
        top = original(torch.from_numpy(x)).detach().numpy()
        if list(np.argsort(-np.where(legal,top,-np.inf),kind='stable')[:2]) != state['top']:
            raise AssertionError('Archived stop ranking changed')
        good = [t['action'] for t in s['trials'] if min(o['frames'] for o in t['outcomes'])>=32
                or all(o['outcome']=='trace_end' for o in t['outcomes'])]
        stops.append((x,legal,mask(good),mask(state['verified'])))
    for row in data['runs']:
        if row['split']!=split:
            continue
        ep = episodes[row['source']][row['episode']]
        anchor = CoverageEnv([ep],worker,verify=True)
        anchor.reset(seed=0,options=dict(episode=0,frame=row['start'],delay=0))
        run = baseline[row['source'],row['episode'],row['start'],row['delay']]
        for i,(v,obs) in enumerate(trajectory_states(anchor,run)):
            if i>=len(run['history']):
                continue
            decision = run['decisions'][i]
            chosen = run['history'][i]['request']
            pair = decision['shortlist']
            fallback = chosen != pair[0]
            if i%8 and not (fallback_events is not None and fallback):
                continue
            x = direction_features(v.scene,obs,v.belief,worker.logits(obs))
            if fallback_events is not None and fallback:
                verified = set()
                small_search(v.scene,v.belief,pair,2,verified=verified)
                if len(pair)!=2 or verified != {chosen} or chosen!=pair[1]:
                    raise AssertionError('Archived fallback changed')
                if fallback_sets is not None:
                    full = set()
                    small_search(v.scene,v.belief,feasible_actions(obs,HOLD),2,verified=full)
                    key = x.tobytes()
                    if key in fallback_sets and fallback_sets[key] != full:
                        raise ValueError('Conflicting fallback labels')
                    fallback_sets[key] = full
                fallback_events.append(dict(source=row['source'],episode=row['episode'],start=row['start'],
                                            delay=row['delay'],frame=v.frame,shortlist=pair,chosen=chosen))
            if x.tobytes() not in seen:
                seen.add(x.tobytes())
                controls.append((x,mask(feasible_actions(obs,HOLD)),run['history'][i]['request']))
    return tensors(stops), tensors(controls)


class BackupRanker(torch.nn.Module):
    """Reuse frozen scores for the first action and learn a backup-only correction."""
    def __init__(self, base, inputs):
        super().__init__()
        self.base = base
        self.adjust = torch.nn.Linear(inputs, 1, bias=False)
        torch.nn.init.zeros_(self.adjust.weight)

    def order(self, x, legal):
        scores = self.base(x).masked_fill(~legal, -torch.inf)
        first = scores.argmax(dim=-1, keepdim=True)
        backup = (scores + self.adjust(x).squeeze(-1)).scatter(-1, first, -torch.inf)
        return torch.cat((first, backup.argmax(dim=-1, keepdim=True)), dim=-1)

    def rank_two(self, x, allowed):
        if len(allowed) < 2:
            return list(allowed), {}
        order = self.order(x, torch.from_numpy(mask(allowed)))
        return order.tolist(), {}


def teacher_labels(data, labels):
    folder = Path('runs')
    sets = folder/'hrl-young-fallback-sets-001.json'
    continuations = folder/'hrl-young-backup-continuations-001.json'
    archive = json.loads(sets.read_text())
    pairs = json.loads(continuations.read_text())
    if (archive['parent'] != data['student'] or archive['labels_sha256'] != digest(labels)
            or pairs['reference_sha256'] != digest(sets) or pairs['student'] != archive['parent']):
        raise ValueError('Teacher references changed')
    training = {(r['source'], r['episode']) for r in data['splits'] if r['split']=='training'}
    rows = archive['rows']
    features, legal, safe = tensors([(np.asarray(r['features'],dtype=np.float32),
                                      mask(r['legal']),mask(r['verified'])) for r in rows])
    index = {}
    for i,r in enumerate(rows):
        for o in r['origins']:
            if (o['source'],o['episode']) not in training:
                raise ValueError('Non-training teacher label')
            index[tuple(o[k] for k in ('source','episode','start','delay','frame'))] = i
    preferences = []
    for r in pairs['rows']:
        delta = r['gain']
        if min(delta)>=0 and max(delta)>=pairs['margin']:
            better,worse = reversed(r['actions'])
        elif max(delta)<=0 and min(delta)<=-pairs['margin']:
            better,worse = r['actions']
        else:
            continue
        origin = r['origins'][0]
        i = index[tuple(origin[k] for k in ('source','episode','start','delay','frame'))]
        if not (safe[i,better] and safe[i,worse]):
            raise ValueError('Unverified preference')
        preferences.append((i,better,worse))
    return (features,legal,safe,torch.tensor(preferences).T), {str(p):digest(p) for p in (sets,continuations)}


def add_next_stops(path, data, labels, training, teacher):
    archive = json.loads(path.read_text())
    previous = json.loads(Path('runs/hrl-young-stop-backup-dual-001/frozen.json').read_text())
    if archive['labels_sha256'] != digest(labels) or archive['parent'] != previous['checkpoint_sha256']:
        raise ValueError('Next-stop teacher changed')
    train_ids = {(r['source'],r['episode']) for r in data['splits'] if r['split']=='training'}
    stop_rows, controls = training
    features, legal, safe, preferences = teacher
    seen = {x.numpy().tobytes() for x in stop_rows[0]}
    seen_safe = {x.numpy().tobytes() for x in features}
    extra, extra_safe = [], []
    for r in archive['states']:
        if (r['source'],r['episode']) not in train_ids:
            raise ValueError('Non-training next stop')
        if not r['trials']:
            continue
        x = np.asarray(r['features'],dtype=np.float32)
        allowed = mask(r['state']['allowed'])
        passed = mask(r['state']['verified'])
        good = mask(int(a) for a,pair in r['trials'].items() if min(t['frames'] for t in pair)>=32
                    or all(t['outcome']=='trace_end' for t in pair))
        if x.tobytes() not in seen and good.any():
            extra.append((x,allowed,good,passed))
            seen.add(x.tobytes())
        if x.tobytes() not in seen_safe:
            extra_safe.append((x,allowed,passed))
            seen_safe.add(x.tobytes())
    if extra:
        stop_rows = tuple(torch.cat(pair) for pair in zip(stop_rows,tensors(extra)))
    if extra_safe:
        features,legal,safe = (torch.cat(pair) for pair in zip((features,legal,safe),tensors(extra_safe)))
    return (stop_rows,controls),(features,legal,safe,preferences),dict(useful=len(extra),feasible=len(extra_safe))


def train_backup(base, stops, controls, protect_executed=False, teacher=None):
    x, legal, good, _ = stops
    use = good.any(1)
    x, legal, good = x[use], legal[use], good[use]
    normal, normal_legal, requested = controls
    model = BackupRanker(base, x.shape[-1])
    with torch.no_grad():
        scores = base(x)
        first = scores.masked_fill(~legal, -torch.inf).argmax(1, keepdim=True)
        rivals = (legal & ~good).scatter(1, first, False)
        ordinary = base(normal).masked_fill(~normal_legal, -torch.inf)
        relied = ordinary.argmax(1) != requested
        ordinary.scatter_(1, ordinary.argmax(1, keepdim=True), -torch.inf)
        fallback = ordinary.argmax(1, keepdim=True)
        if teacher is not None:
            features, allowed, safe, (indices, better, worse) = teacher
            raw = base(features)
            unsafe = (allowed & ~safe).scatter(1, raw.masked_fill(~allowed,-torch.inf).argmax(1,keepdim=True), False)
    optimizer = torch.optim.Adam(model.adjust.parameters(), lr=.03)
    for _ in range(100):
        logits = scores + model.adjust(x).squeeze(-1)
        margin = logits.masked_fill(~rivals, -torch.inf).amax(1) - logits.masked_fill(~good, -torch.inf).amax(1)
        ranking = ordinary + model.adjust(normal).squeeze(-1)
        other = ranking.scatter(1, fallback, -torch.inf).amax(1)
        protect = (other - ranking.gather(1, fallback).squeeze(1) + .25).relu()
        loss = (margin + .5).relu().mean() + protect.mean() + .01*model.adjust.weight.square().mean()
        if teacher is not None:
            scores_all = raw + model.adjust(features).squeeze(-1)
            fail = scores_all.masked_fill(~unsafe,-torch.inf).amax(1)
            passed = scores_all.masked_fill(~safe,-torch.inf).amax(1)
            pair_loss = (.25 + scores_all[indices,worse] - scores_all[indices,better]).relu()
            loss = ((margin+.5).relu().mean() + protect[~relied].mean()
                    + (.25+fail-passed).relu().mean() + pair_loss.mean() + .01*model.adjust.weight.square().mean())
        elif protect_executed:
            loss = loss + protect[relied].mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def train(base, stops, controls):
    x,legal,good,_ = stops
    use = good.any(1)
    x,legal,good = x[use],legal[use],good[use]
    normal = controls[0]
    with torch.no_grad():
        targets = base(normal)
    model = deepcopy(base)
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    for _ in range(100):
        logits = model(x)
        best = logits.masked_fill(~good,-1e6).amax(1)
        second = logits.masked_fill(~(legal & ~good),-1e6).topk(2).values[:,1]
        loss = (second+.5-best).relu().mean() + (model(normal)-targets).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


@torch.no_grad()
def metrics(model, base, stops, controls):
    x,legal,good,verified = stops
    def order(m, x, legal):
        if isinstance(m, BackupRanker):
            return m.order(x, legal)
        return m(x).masked_fill(~legal,-1e6).argsort(descending=True,stable=True)[:,:2]
    top = order(model,x,legal)
    rank = base(x).masked_fill(~legal,-torch.inf).argsort(descending=True,stable=True)
    ranks = good.gather(1,rank)[good.any(1)].int().argmax(1)+1
    x,legal,chosen = controls
    old,new = [order(m,x,legal) for m in (base,model)]
    return dict(original_target_ranks=ranks.tolist(),fallback_controls=int((old[:,0]!=chosen).sum()),
                retained_fallback=int(((old[:,0]!=chosen) & (new[:,1]==chosen)).sum()),
                same_backup=int((old[:,1]==new[:,1]).sum()),stops=len(top),any_verified=int(verified.gather(1,top).any(1).sum()),
                useful_stops=int(good.any(1).sum()),useful_hits=int(good.gather(1,top).any(1).sum()),
                controls=len(x),same_first=int((old[:,0]==new[:,0]).sum()),
                kept_request=int((new==chosen[:,None]).any(1).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--backup-only', action='store_true')
    parser.add_argument('--protect-executed', action='store_true')
    parser.add_argument('--set-preferences', action='store_true')
    parser.add_argument('--next-stops', type=Path)
    args = parser.parse_args()
    if args.next_stops and not args.set_preferences:
        parser.error('--next-stops requires --set-preferences')
    if args.set_preferences and not args.protect_executed:
        parser.error('--set-preferences requires --protect-executed')
    if args.protect_executed and not args.backup_only:
        parser.error('--protect-executed requires --backup-only')
    out = args.output
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    labels = Path('runs/hrl-young-stop-rescues-cache-001.json')
    data = json.loads(labels.read_text())
    ref = Path('runs/hrl-young-escape-gate-cache-001.json')
    if digest(ref)!=data['inputs'][str(ref)] or digest(BASE)!=data['worker']:
        raise ValueError('Inputs changed')
    baseline = {(c['source'],c['episode'],c['start'],c['delay']):c['runs']['baseline']
                for c in json.loads(ref.read_text())['cases']}
    parent = json.loads((PREVIOUS/'report.json').read_text())['pooled']
    base = load_student(PREVIOUS,parent['checkpoint'],data['student'],parent['inputs'])
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE,device='cpu')
    worker = ReplayWorker(backend.action_logits,prune_failed=True)
    episodes = {}
    for source,h in data['sources'].items():
        path = Path(source)
        if digest(path)!=h:
            raise ValueError('Capture changed')
        episodes[source] = {e.number:e for e in load_capture(path,data['worker'],cached_shadow=True)}
    events = dict(training=[],validation=[])
    training = collect('training',data,baseline,episodes,worker,base,events['training'] if args.protect_executed else None)
    teacher, sources = teacher_labels(data,labels) if args.set_preferences else (None,{})
    fit_data = training
    added = None
    if args.next_stops:
        fit_data, teacher, added = add_next_stops(args.next_stops,data,labels,training,teacher)
        sources[str(args.next_stops)] = digest(args.next_stops)
    candidate = train_backup(base,*fit_data,protect_executed=args.protect_executed,teacher=teacher) if args.backup_only else train(base,*training)
    checkpoint = out/'student.pt'
    torch.save(candidate.adjust.state_dict() if args.backup_only else candidate.state_dict(),checkpoint)
    frozen = dict(parent=data['student'],checkpoint_sha256=digest(checkpoint),labels_sha256=digest(labels),
                  splits=data['splits'],next_stop_counts=added,teacher_sources=sources,protect_executed=args.protect_executed,backup_only=args.backup_only,steps=100,learning_rate=.03 if args.backup_only else .001,margin=.5,control_stride=8)
    (out/'frozen.json').write_text(json.dumps(frozen,indent=2))
    if args.backup_only:
        model = BackupRanker(base,parent['inputs'])
        model.adjust.load_state_dict(torch.load(checkpoint,weights_only=True))
        model.eval()
    else:
        model = load_student(out,checkpoint.name,frozen['checkpoint_sha256'],parent['inputs'])
    report = dict(training=metrics(model,base,*training))
    val_sets = {} if args.set_preferences else None
    validation = collect('validation',data,baseline,episodes,worker,base,events['validation'] if args.protect_executed else None,val_sets)
    report['validation'] = metrics(model,base,*validation)
    if args.protect_executed:
        report['fallback_events'] = events
        previous = Path('runs/hrl-young-stop-backup-001')
        prior = json.loads((previous/'frozen.json').read_text())
        if prior['parent']!=data['student'] or digest(previous/'student.pt')!=prior['checkpoint_sha256']:
            raise ValueError('Previous backup changed')
        old_backup = BackupRanker(base,parent['inputs'])
        old_backup.adjust.load_state_dict(torch.load(previous/'student.pt',weights_only=True))
        report['prior_validation'] = metrics(old_backup,base,*validation)
    if teacher is not None:
        x,legal,safe,(idx,better,worse) = teacher
        with torch.no_grad():
            backup = model.order(x,legal)[:,1]
            scores = base(x)+model.adjust(x).squeeze(-1)
            report['training_set_hits'] = int(safe[torch.arange(len(x)),backup].sum())
            report['pair_hits'] = (scores[idx,better]>scores[idx,worse]).tolist()
            vx,vl,_ = validation[1]
            actions = model.order(vx,vl)[:,1].tolist()
            report['validation_set_hits'] = sum(a in val_sets[f.numpy().tobytes()] for a,f in zip(actions,vx)
                                                if f.numpy().tobytes() in val_sets)
            report['validation_set_count'] = len(val_sets)
    cases = []
    for row in data['runs']:
        if row['split']!='validation':
            continue
        source,episode,start,delay = (row[k] for k in ('source','episode','start','delay'))
        anchor = CoverageEnv([episodes[source][episode]],worker,verify=True)
        anchor.reset(seed=0,options=dict(episode=0,frame=start,delay=0))
        run = rollout(anchor,delay,model)
        if any(len(r['shortlist'])>2 or r['checked']>20 for r in run['decisions']):
            raise AssertionError('Budget exceeded')
        cases.append(dict(source=source,episode=episode,start=start,delay=delay,
                          baseline_end=row['end'],baseline_outcome=row['outcome'],candidate=run))
    if len(cases)!=24:
        raise AssertionError('Incomplete validation')
    (out/'report.json').write_text(json.dumps(dict(**report,cases=cases),allow_nan=False))
    print(report)


if __name__=='__main__':
    main()
