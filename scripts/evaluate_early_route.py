"""Run the frozen preventive student and compare full trajectories."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.audit_blind_search import run
from scripts.balance_pair_supervision import GROUPS as HISTORICAL, replay_episodes
from scripts.blind_wait_stop import load_capture
from scripts.check_sequential_shadow import CAPTURE
from scripts.distill_early_route import PLAN, load, predict
from scripts.label_early_route import (
    BASELINE, GROUPS, OUT, ROOT, anchor_at, archives, check, digest, fingerprint, groups,
    imminent, intervene, prepare, profiled, read, save, setup, training,
)
from scripts.profile_sequential_search import FROZEN, previous


EXTERNAL = (*HISTORICAL,'previous','recent')


def student_policy(models, student, threshold):
    class Student(profiled(models,3,5)):
        fired = False

        def _search_pair(self,top,details):
            if not self.fired:
                score,action = predict(student,self.student_input,self.full_ranking[:5])
                details.update(risk=score,candidate=action,rank=self.full_ranking.index(action)+1)
                if threshold is not None and score>=threshold:
                    self.fired = True
                    return intervene(self,action,details)
            return super()._search_pair(top,details)
    return Student


def complete(row):
    return row['outcome']=='trace_end'


def evaluate(ep,c,models,student,plan,ref=None):
    worker,parent,_ = setup()
    anchor = anchor_at(ep,worker,c)
    row = dict(group=fingerprint(ep),source=ep.source,episode=ep.number,start=c['start'],delay=c['delay'])
    for arm,threshold in [('base',None),*plan['thresholds'].items()]:
        cls = student_policy(models,student,threshold)
        env = prepare(anchor,parent,None,c['delay'],env_class=cls)
        result = run(env)
        for d in env.audit:
            check(d)
        if result['outcome'] not in ('trace_end','no_verified_route','collision'):
            raise ValueError('Unexpected outcome')
        row[arm] = result
        result['margin_contact'] = env.padded_contact
        if arm=='base':
            if ref is not None and any(result[k]!=ref[k] for k in
                    ('end','outcome','actions','peak','edges','decisions','fallback')):
                raise ValueError('Frozen trajectory changed')
            visits = row['visits'] = [dict(frame=d['frame'],score=d['risk'],action=d['candidate'],rank=d['rank'],
                     imminent=imminent(d['frame'],env.frame,result['outcome'])) for d in env.audit[:len(result['actions'])]]
            continue
        base = row['base']
        trigger = next((v for v in visits if v['score']>=threshold),None)
        fired = [d for d in env.audit if 'intervention' in d]
        if len(fired)>1:
            raise ValueError('Repeated intervention')
        # A final unsuccessful search has no executable direction.
        if trigger is None:
            if (base['actions']!=result['actions'] or base['end']!=result['end'] or
                    base['outcome']!=result['outcome']):
                raise ValueError('Changed trajectory without a trigger')
        else:
            d, = fired
            if (d['frame']!=trigger['frame'] or d['intervention']!=trigger['action'] or
                    d['risk']!=trigger['score']):
                raise ValueError('Off-policy trigger')
            pos = (d['frame']-c['start'])//4
            if result['actions'][:pos]!=base['actions'][:pos]:
                raise ValueError('Original prefix changed')
            trigger = dict(**trigger,original=base['actions'][pos][1],executed=result['actions'][pos][1],
                           pair=d['tested_pair'],checked=d['checked'])
        result['trigger'] = trigger
        result['terminal_attempt'] = bool(fired and not trigger)
    return row


def cases(name, models):
    if isinstance(name,int):
        refs = archives()
        for ep,c,nets,_ in training({groups()[name]}):
            yield ep,c,nets,refs[ep.source,ep.number,c['start'],c['delay']]
    elif name=='previous':
        original = read(OUT/'fallback-five-previous-001.json')['paths']
        for (ep,c,_,_),ref in zip(previous(models),original,strict=True):
            yield ep,c,models,ref
    elif name=='recent':
        data = read(OUT/'fallback-replay-002.json')
        if data['capture']!=digest(CAPTURE):
            raise ValueError('Changed capture')
        for ep in load_capture(CAPTURE,models['worker'],budget_student=models['parent']):
            if data['fingerprints'][ep.number-1]!=fingerprint(ep):
                raise ValueError('Changed episode')
            for c in data['paths']:
                if c['episode']==ep.number:
                    yield ep,c,models,c['five']
    else:
        for ep,key,items in replay_episodes(name,read(FROZEN)):
            for c in items:
                yield ep,c,models,None


def shard(name):
    path = ROOT/f'eval-{name}.json'
    if path.exists():
        if read(path)['plan']!=digest(PLAN):
            raise ValueError('Stale evaluation')
        return
    _,_,models = setup()
    plan = read(PLAN)
    if plan['baseline']!=digest(BASELINE):
        raise ValueError('Changed training data')
    train = isinstance(name,int)
    student = load(plan,name if train else -1)
    rows = []
    for ep,c,nets,ref in cases(name,models):
        row = evaluate(ep,c,nets,student,plan,ref)
        if (row['group'] in groups()) != train:
            raise ValueError('Wrong split')
        rows.append(row)
    if train:
        check_fold(rows,name,plan)
    save(path,dict(plan=digest(PLAN),paths=rows))
    print(name,len(rows),[sum(complete(r[a]) for r in rows) for a in ('base',*plan['thresholds'])],flush=True)


def check_fold(rows,i,plan):
    path = ROOT/f'labels-{i}.json'
    if digest(path)!=plan['labels'][path.name]:
        raise ValueError('Labels changed')
    expected = plan['checks'][i]
    seen = [v for r in rows for v in r['visits']]
    np.testing.assert_allclose([v['score'] for v in seen],expected['scores'],rtol=0,atol=2e-6)
    if [v['action'] for v in seen]!=expected['actions'] or expected['group']!=groups()[i]:
        raise ValueError('Different held-out decisions')
    for row,p in zip(rows,read(path)['paths'],strict=True):
        offers = {(v['frame'],t['action']):t for v in p['visits'] for t in v['offers']}
        for arm in plan['thresholds']:
            event = row[arm]['trigger']
            if event and (event['frame'],event['action']) in offers:
                trial = offers[event['frame'],event['action']]
                if any(row[arm][k]!=trial[k] for k in ('outcome','end')) or event['action']!=event['executed']:
                    raise ValueError('Teacher and student continuations differ')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=7)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(shard,[*EXTERNAL,*range(GROUPS)]))
