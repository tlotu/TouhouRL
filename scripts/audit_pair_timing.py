"""Enumerate the timing of up to two frozen head proposals on historical replays."""
import argparse
from copy import copy

import numpy as np
import torch

from scripts.audit_protected_departures import state_key
from scripts.audit_sequence_pilot_handoffs import prepare, selected
from scripts.balance_pair_supervision import GROUPS, replay_episodes
from scripts.check_fixed_pair_labels import choose
from scripts.collect_pair_context import ContextOrder
from scripts.distill_pair_heads import FROZEN, selector
from scripts.evaluate_replay_budget import small_search
from scripts.label_context_changes import endpoint
from scripts.label_fixed_pair_delays import OUT, anchor_at, digest, load_nets, load_worker, read, save
from scripts.label_gap_candidates import check


ARCHIVE = OUT/'right-guard-summary.json'
FIRST = OUT/'heads-first-only.json'
PARTS = 3


def path_key(row):
    return row['fingerprint'],row['start'],row['delay']


def finished(env, info):
    return dict(end=env.frame,outcome=info['outcome'],position=env.position.tolist(),
                failed_pair=env.audit[-1]['shortlist'] if info['outcome']=='no_verified_route' else [])


def alternative(env, action):
    # Replay the same two-candidate search in a separate offline branch.
    fork = copy(env)
    decision = env.audit[-1]
    fork.audit,fork.history,fork.edges,fork.times = [decision],[],[],[]
    fork.delayed_checks,fork.forecasts = env.delayed_checks.copy(),env.forecasts.copy()

    def select(geometry):
        if geometry!=decision['geometry'] or set(geometry)!={0,3}:
            raise ValueError('Verified candidate pair changed')
        return action

    fork.choices,checked = small_search(fork.scene,fork.belief,decision['shortlist'],2,select_verified=select)
    if checked!=decision['checked'] or checked>20 or selected(fork)!=action:
        raise ValueError('Changed branch budget or action')
    return fork


class Tree:
    """Share suffixes only within an episode, delay and intervention stage."""
    def __init__(self,model):
        self.network = selector(model)
        self.cache = {}
        self.visited = [0,0,0]

    def offer(self, env, stage):
        d = env.audit[-1]
        if stage==2 or 'context' not in d:
            return None
        net = self.network
        coef,bias = net.heads[stage]
        scores = np.tanh(d['context'] @ net.projection+net.offset) @ coef + bias
        original = selected(env)
        action = choose(scores,original)
        if action==original:
            return None
        if {action,original}!={0,3}:
            raise ValueError('Unexpected proposal')
        return dict(frame=env.frame,head=stage,original=original,action=action,
                    inputs=d['context'],scores=scores.tolist())

    def walk(self, env, stage=0):
        # Waiting always follows the parent. Branch only when a change is proposed.
        chain = []
        while True:
            d = env.audit[-1]
            check(d)
            key = (env.fixed_delay,stage,state_key(env),tuple(d.get('context',())))
            if key in self.cache:
                suffix = self.cache[key]
                break
            self.visited[stage] += 1
            change = self.offer(env,stage)
            if change:
                fork = alternative(env,change['action'])
                _,_,done,_,info = fork.step(0)
                if fork.history[-1]['request']!=change['action'] or fork.history[-1]['frame']!=env.frame:
                    raise ValueError('Intervention execution mismatch')
                after = (finished(fork,info),()) if done else self.walk(fork,stage+1)
                change['after'] = after
            chain.append((key,change))
            _,_,done,_,info = env.step(0)
            if done:
                suffix = (finished(env,info),())
                break
        for key,change in reversed(chain):
            if change:
                suffix = (suffix[0],(change,*suffix[1]))
            self.cache[key] = suffix
        return suffix


def resolve(tree, indices):
    changes = []
    for index in indices:
        if index>=len(tree[1]):
            break
        option = tree[1][index]
        changes.append({k:v for k,v in option.items() if k!='after'})
        tree = option['after']
    return dict(**tree[0],changes=changes)


def collect(name,part):
    plan,old,first = read(FROZEN),read(ARCHIVE),read(FIRST)
    if (plan['limit']!=2 or old['frozen']!=digest(OUT/'right-guard-frozen.json')
            or read(OUT/'right-guard-frozen.json')['frozen']!=digest(FROZEN)
            or first['reference']!=digest(OUT/'heads-summary.json')):
        raise ValueError('Model or reference mismatch')
    controls = {path_key(r):r for r in old['paths']}
    single = {path_key(r):r['first'] for r in first['paths']}
    worker,parent = load_worker(),load_nets()['parent']
    for i,(ep,key,cases) in enumerate(replay_episodes(name,plan)):
        if i%PARTS!=part:
            continue
        path = OUT/f'timing-tree-{name}-{i}.json'
        if path.exists() and read(path)['archive']==digest(ARCHIVE):
            continue
        engine = Tree(plan['students']['heads'])
        rows = []
        cases = sorted(cases,key=lambda c:(c['delay'],c['start']))
        for case in cases:
            ref = controls[key,case['start'],case['delay']]
            if rows and rows[-1]['delay']!=case['delay']:
                engine.cache.clear()
            root = prepare(anchor_at(ep,worker,case),parent,None,case['delay'],env_class=ContextOrder)
            tree = engine.walk(root)
            now = resolve(tree,[0,0])
            if (endpoint(tree[0])!=endpoint(ref['parent']) or endpoint(now)!=endpoint(ref['heads'])
                    or now['changes']!=ref['original'] or endpoint(resolve(tree,[0]))!=endpoint(single[path_key(ref)])):
                raise ValueError('Archived trajectory mismatch')
            row = {k:ref[k] for k in ('fingerprint','source','episode','start','delay')}
            row['tree'] = tree
            rows.append(row)
            print(name,ep.number,case['start'],case['delay'],len(tree[1]),sum(len(t['after'][1]) for t in tree[1]),
                  engine.visited,flush=True)
        save(path,dict(archive=digest(ARCHIVE),heads=digest(FROZEN),first=digest(FIRST),
                       visited=engine.visited,paths=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=GROUPS)
    parser.add_argument('part',type=int,choices=range(PARTS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    collect(args.name,args.part)
