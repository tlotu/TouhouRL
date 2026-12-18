"""Label the first disagreement: skip one proposal or return to the parent."""
import argparse
from copy import copy

import numpy as np
import torch

from scripts.audit_departure_stop_recovery import stop_state
from scripts.audit_protected_departures import branch
from scripts.audit_sequence_pilot_handoffs import prepare, selected
from scripts.balance_pair_supervision import SOURCES, TRAIN, replay_episodes
from scripts.check_fixed_pair_labels import choose
from scripts.collect_pair_context import ContextOrder
from scripts.distill_pair_heads import CONFIG, FROZEN, TARGETS, predict, selector
from scripts.distill_right_guard import PLAN
from scripts.label_context_changes import BASE, endpoint, identity
from scripts.label_first_right import fold
from scripts.label_fixed_pair_delays import LabelAudit, OUT, anchor_at, digest, load_nets, load_worker, read, save
from scripts.label_gap_candidates import check, rollout


PARTS = 4


def pair(root,model,delay,cache):
    observed = []

    class Capture(selector(model)):
        def _select(self, geometry, details):
            action = super()._select(geometry,details)
            if details.get('changed') and self.stage==0:
                observed.append(dict(frame=self.frame,action=action,original=3-action,
                                     inputs=details['context'],scores=details['scores']))
            return action

    original = selected(root)
    wait = rollout(root,Capture,original,delay,0,{})
    stop_root = copy(root)
    stop_root.__class__ = LabelAudit
    stop = branch(stop_root,original,delay,cache)
    if wait['changes']:
        event, = observed
        first = wait['changes'][0]
        if (first['frame']<=root.frame or first['frame']!=event['frame'] or first['action']!=event['action']):
            raise ValueError('Invalid next proposal')
    elif observed or endpoint(wait)!=stop:
        raise ValueError('Unchanged path diverged')
    return dict(delay=delay,wait=wait,stop=stop,next=observed[0] if observed else None,
                gain=wait['end']-stop['end'],
                completed=int(wait['outcome']=='trace_end')-int(stop['outcome']=='trace_end'))


def collect(ep,cases,old,model,worker,parent):
    archive = {(p['start'],p['delay']):p for p in old['paths']}
    roots,paths,index,cache = [],[],{},{}
    for case in cases:
        ref = archive.pop((case['start'],case['delay']))
        if endpoint(ref['parent'])!=endpoint(case['parent']):
            raise ValueError('Parent reference differs')
        env = prepare(anchor_at(ep,worker,case),parent,None,case['delay'],env_class=ContextOrder)
        hit = None
        while True:
            d = env.audit[-1]
            check(d)
            if 'context' in d:
                scores = predict(model,np.array(d['context']),0)
                action = choose(scores,selected(env))
                if action!=selected(env):
                    proposal = dict(frame=env.frame,inputs=d['context'],original=selected(env),
                                    action=action,scores=scores.tolist(),head=0)
                    if not ref['changes'] or ref['changes'][0]!=proposal:
                        raise ValueError('Different first proposal')
                    state = dict(frame=env.frame,position=env.position.tolist(),**stop_state(env))
                    ident = identity(state,d['context'])
                    if ident not in index:
                        trials = [pair(env,model,lag,cache) for lag in (0,1)]
                        index[ident] = len(roots)
                        roots.append(dict(state=state,proposal=proposal,trials=trials))
                    hit = index[ident]
                    trial = roots[hit]['trials'][case['delay']]
                    if trial['stop']!=endpoint(ref['parent']) or roots[hit]['proposal']!=proposal:
                        raise ValueError('Divergent stop branch')
                    break
            _,_,done,_,info = env.step(0)
            if done:
                if ref['changes'] or dict(end=env.frame,outcome=info['outcome'])!=endpoint(ref['parent']):
                    raise ValueError('Missing disagreement')
                break
        paths.append(dict(start=case['start'],delay=case['delay'],root=hit,now=endpoint(ref['context']),
                          stop=endpoint(ref['parent']),wait=endpoint(trial['wait'] if hit is not None else ref['parent'])))
    if archive:
        raise ValueError('Missing training paths')
    return dict(episode=ep.number,roots=roots,paths=paths)


def main(name,part):
    plan,guard = read(FROZEN),read(PLAN)
    plan['training'] = read(BASE)['training']
    if (plan['targets']!=digest(TARGETS) or CONFIG!=plan['config'] or guard['frozen']!=digest(FROZEN)
            or plan['training']!=digest(TRAIN) or plan['limit']!=2):
        raise ValueError('Frozen references differ')
    worker,parent = load_worker(),load_nets()['parent']
    for i,(ep,key,cases) in enumerate(replay_episodes(name,plan)):
        if i%PARTS!=part:
            continue
        old = OUT/f'first-right-{name}-{i%2}.json'
        if digest(old)!=guard['sources'][old.name]:
            raise ValueError('Source changed')
        path = OUT/f'wait-stop-labels-{name}-{ep.number}.json'
        if path.exists() and read(path)['heads']==digest(FROZEN):
            continue
        result = collect(ep,cases,read(old)['episodes'][key],fold(plan,key),worker,parent)
        save(path,dict(heads=digest(FROZEN),archive=digest(old),source=name,group=key,**result))
        print(name,ep.number,len(result['roots']),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',choices=SOURCES)
    parser.add_argument('part',type=int,choices=range(PARTS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args.source,args.part)
