"""Freeze and evaluate a single prospective wait/stop comparison."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.audit_budget_capture_ties import fingerprint
from scripts.audit_sequence_pilot_handoffs import prepare, selected
from scripts.compare_motion_shadow import BASE, load_capture, load_models, verify_shadow
from scripts.compare_verified_order import summarize
from scripts.collect_pair_context import ContextOrder
from scripts.distill_pair_heads import FROZEN, consume
from scripts.distill_wait_stop import MODEL, gate_class
from scripts.label_fixed_pair_delays import OUT, anchor_at, digest, load_nets, load_worker, read, save
from scripts.report_pair_timing import complete


PLAN = OUT/'blind-wait-001.json'
RESULT = OUT/'blind-wait-001-results.json'
CAPTURE = Path('runs/laser-budget-wait-blind-001.jsonl')
ARMS = ('parent','wait','next_safe')


def history():
    seen = {}
    for path in sorted(Path('runs').glob('laser-*.jsonl')):
        ids = {}
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get('event')!='transition' or 'observation' not in row:
                    continue
                h = ids.setdefault(row['episode'],hashlib.sha256())
                for key,value in sorted(row['observation'].items()):
                    h.update(np.asarray(value,dtype=np.float32).tobytes())
        seen[str(path)] = [h.hexdigest() for h in ids.values()]
    return seen


def weights():
    gate,heads = read(MODEL),read(FROZEN)
    if gate['heads']!=digest(FROZEN) or heads['limit']!=2:
        raise ValueError('Changed gate dependency')
    parent = load_nets()['parent']
    h = hashlib.sha256()
    for name,tensor in sorted(parent.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().numpy().tobytes())
    return parent,dict(worker=digest(BASE),parent=h.hexdigest(),heads=digest(FROZEN),
                       gate=digest(MODEL),shadow=load_models()[1],student=gate['models']['next_safe'],
                       proposal=heads['students']['heads'])


def freeze():
    if CAPTURE.exists():
        raise ValueError('Capture predates freeze')
    _,models = weights()
    seen = history()
    excluded = {h for ids in seen.values() for h in ids}
    prior = read(OUT/'wait-stop-summary.json')
    known = {r['fingerprint'] for r in prior['paths']+read(MODEL)['checks']}
    if not known<=excluded or len(known)!=29:
        raise ValueError('Missing earlier training or evaluation episodes')
    save(PLAN,dict(models=models,history=seen,capture=str(CAPTURE),episodes=3,starts=[0,340],
                   delays=[0,1],arms=list(ARMS),limit=2,
                   protocol='Use every calibrated start, fixed delays, same parent pair. '
                            'Check parent losses first, then wait rescues retained and paired frame gains. '
                            'Completion means trace end. No tuning.'))
    print('Frozen',len(excluded),'previous episodes excluded',digest(PLAN))


def run_arm(ep,case,worker,parent,models,arm):
    events,changes,actions = [],[],[]
    cls = ContextOrder
    if arm!='parent':
        # A constant positive readout accepts the next proposal unconditionally.
        gate = models['student'] if arm=='next_safe' else dict(coef=[0.]*6,bias=1.)
        cls = gate_class(models['proposal'],'next_safe',gate,events)
    env = prepare(anchor_at(ep,worker,case),parent,None,case['delay'],env_class=cls)
    while True:
        d = env.audit[-1]
        move = selected(env)
        if d.get('changed'):
            change = dict(frame=env.frame,action=move)
            changes.append(change)
            consume(env,change,len(changes))
            if len(changes)==2:
                env.coef = None
        if move is not None:
            actions.append((env.frame,move))
        _,_,done,_,info = env.step(0)
        if move is not None and env.history[-1]['request']!=move:
            raise ValueError('Request changed')
        if done:
            break
    if len(changes)>2 or len(events)>1:
        raise ValueError('Decision budget exceeded')
    result = summarize(dict(start=env.start,end=env.frame,outcome=info['outcome'],decisions=env.audit))
    return dict(**result,changes=changes,events=events,actions=actions)


def validate(row):
    parent,wait,safe = (row[k] for k in ARMS)
    if [t['event'] for t in wait['events']]!=[t['event'] for t in safe['events']]:
        raise ValueError('Decision point differs')
    if wait['events']:
        point = wait['events'][0]['event']
        if not wait['changes'] or wait['changes'][0]['frame']!=point['frame']:
            raise ValueError('Wait baseline failed to intervene')
        prefix = lambda r:[a for a in r['actions'] if a[0]<point['frame']]
        if prefix(parent)!=prefix(wait):
            raise ValueError('Pre-decision prefix differs')
    elif wait['actions']!=parent['actions'] or wait['changes']:
        raise ValueError('Unexpected intervention')
    target = wait if safe['events'] and safe['events'][0]['choice']=='wait' else parent
    for field in ('end','outcome','actions','changes'):
        if safe[field]!=target[field]:
            raise ValueError('Protected path differs from its selected branch')


def totals(rows):
    result = {}
    for arm in ARMS:
        delta = [complete(r[arm])-complete(r['parent']) for r in rows]
        gain = [r[arm]['frames']-r['parent']['frames'] for r in rows]
        result[arm] = dict(complete=sum(complete(r[arm]) for r in rows),rescued=delta.count(1),
                           lost=delta.count(-1),frames=sum(r[arm]['frames'] for r in rows),gain=sum(gain),
                           longer=sum(g>0 for g in gain),shorter=sum(g<0 for g in gain),
                           decisions=sum(r[arm]['decisions'] for r in rows),
                           intervened=sum(bool(r[arm]['changes']) for r in rows))
    return result

def load_blind(plan):
    if plan['capture']!=str(CAPTURE) or plan['arms']!=list(ARMS) or plan['limit']!=2:
        raise ValueError('Changed protocol')
    with CAPTURE.open() as f:
        header = json.loads(next(f))
    frozen = plan['models']
    if header.get('budget_comparison')!=frozen['shadow']:
        raise ValueError('Unexpected capture controller')
    episodes = load_capture(CAPTURE,frozen['worker'],budget_student=frozen['shadow']['motion'])
    hashes = [fingerprint(e) for e in episodes]
    seen = {h for ids in plan['history'].values() for h in ids}
    if len(episodes)!=plan['episodes'] or len(set(hashes))!=len(episodes) or seen.intersection(hashes):
        raise ValueError('Duplicate or incomplete blind capture')
    return episodes


def evaluate(number):
    plan = read(PLAN)
    parent,models = weights()
    if models!=plan['models']:
        raise ValueError('Weights differ from freeze')
    ep, = [e for e in load_blind(plan) if e.number==number]
    worker = load_worker()
    rows,skipped = [],[]
    for start in plan['starts']:
        if start not in ep.priors:
            skipped.append(start)
            continue
        for delay in plan['delays']:
            row = dict(episode=ep.number,start=start,delay=delay)
            for arm in ARMS:
                row[arm] = run_arm(ep,row,worker,parent,models,arm)
            validate(row)
            rows.append(row)
            print(number,start,delay,[row[k]['end'] for k in ARMS],flush=True)
    save(OUT/f'blind-wait-001-ep{number}.json',dict(plan=digest(PLAN),capture=digest(CAPTURE),
         fingerprint=fingerprint(ep),skipped=skipped,paths=rows))


def report():
    plan = read(PLAN)
    episodes = load_blind(plan)
    live = verify_shadow(CAPTURE)
    if len(live['outcomes'])!=len(episodes):
        raise ValueError('Incomplete capture')
    rows,skipped = [],[]
    for ep in episodes:
        shard = read(OUT/f'blind-wait-001-ep{ep.number}.json')
        if (shard['plan']!=digest(PLAN) or shard['capture']!=digest(CAPTURE)
                or shard['fingerprint']!=fingerprint(ep)):
            raise ValueError('Mixed recordings or policies')
        expected = [(ep.number,s,d) for s in plan['starts'] if s in ep.priors for d in plan['delays']]
        if [(r['episode'],r['start'],r['delay']) for r in shard['paths']]!=expected:
            raise ValueError('Missing cases')
        for row in shard['paths']:
            validate(row)
        rows.extend(shard['paths'])
        skipped.extend([[ep.number,s] for s in shard['skipped']])
    if not rows:
        raise ValueError('No calibrated starts')
    result = dict(plan=digest(PLAN),capture=digest(CAPTURE),live=live,skipped=skipped,
                  fingerprints=[fingerprint(ep) for ep in episodes],totals=totals(rows),
                  gates=sum(bool(r['next_safe']['events']) for r in rows),
                  by_delay=[totals([r for r in rows if r['delay']==d]) for d in plan['delays']],
                  by_episode=[totals([r for r in rows if r['episode']==e.number]) for e in episodes],paths=rows)
    save(RESULT,result)
    print(result['totals'],result['gates'],skipped)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['freeze','1','2','3','report'])
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    if stage=='freeze':
        freeze()
    elif stage=='report':
        report()
    else:
        evaluate(int(stage))
