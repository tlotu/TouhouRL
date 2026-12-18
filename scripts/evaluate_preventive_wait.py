"""Audit a single optional retry after a frozen preventive rejection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns

from scripts.distill_preventive_wait import (
    FROZEN, MAIN, MODEL, OUT, PRIMARY, REPORT, decide, digest, gate_paths, groups, read, save, score,
)
from scripts.evaluate_early_gate import summarize
from scripts.evaluate_early_route import EXTERNAL, GROUPS, check, fingerprint, run
from scripts.label_preventive_wait import (
    ARM, PLAN, anchor_at, cases, event, intervene, load, prepare, profiled, references, setup,
)


def policy(models,student,threshold,gate,head,reopen=None,veto=None,rerank=None):
    if veto is not None and rerank is not None:
        raise ValueError('Choose only one retry rule')
    class Retry(profiled(models,3,5)):
        initial = retry = wait_score = wait_ms = None
        exception = exception_ms = None
        vetoed = False
        predictions = 0
        closed = False

        def _search_pair(self,top,details):
            if not self.closed:
                self.predictions += 1
                offer = event(self,student,threshold)
                if offer is not None:
                    self.closed = True
                    if self.initial is None:
                        self.initial = offer
                        if score(gate,offer['inputs'])>0:
                            return intervene(self,offer['action'],details)
                        start = perf_counter_ns()
                        self.wait_score = decide(head,offer) if head is not None else 1.
                        self.wait_ms = (perf_counter_ns()-start)*1e-6
                        self.closed = self.wait_score<=0
                        if self.closed and reopen is not None:
                            start = perf_counter_ns()
                            self.exception = score(reopen,offer['inputs'])
                            self.exception_ms = (perf_counter_ns()-start)*1e-6
                            self.closed = self.exception<=0
                    else:
                        self.retry = offer
                        if self.exception is not None and veto is not None:
                            self.vetoed = veto(self,self.initial,offer)
                        if not self.vetoed:
                            action = offer['action']
                            if self.exception is not None and rerank is not None:
                                action = rerank(self,self.initial,offer)
                            return intervene(self,action,details)
            return super()._search_pair(top,details)
    return Retry


def rollout(anchor,parent,cls,delay,old):
    env = prepare(anchor,parent,None,delay,env_class=cls)
    trial = run(env)
    trial['margin_contact'] = env.padded_contact
    for d in env.audit:
        check(d)
    if sum('intervention' in d for d in env.audit)>1:
        raise ValueError('Repeated intervention')
    if bool(env.initial)!=bool(old['event']) or (env.initial and any(
            old['event'][k]!=v for k,v in env.initial.items())):
        raise ValueError('Different first trigger')
    if env.retry and (env.retry['frame']<=env.initial['frame'] or old['executed']!='base'):
        raise ValueError('Invalid retry')
    return env,trial


def evaluate(ep,c,nets,old,ref,student,threshold,gate,heads,expected):
    worker,parent,_ = setup()
    anchor = anchor_at(ep,worker,c)
    rejected = bool(old['proposal'] and old['scores'][PRIMARY]<=0)
    stop = ref[old['executed']]
    cls = policy(nets,student,threshold,gate,heads[MAIN])
    env,trial = rollout(anchor,parent,cls,c['delay'],old)
    active = rejected and env.wait_score>0
    if not active and any(stop[k]!=v for k,v in trial.items()):
        raise ValueError('Non-waiting arm changed')
    wait,offer = trial,env.retry
    if rejected and not active:
        cls = policy(nets,student,threshold,gate,None)
        alternate,wait = rollout(anchor,parent,cls,c['delay'],old)
        offer = alternate.retry
    if rejected:
        alarms = [v for v in ref['visits'] if v['score']>=threshold]
        if not alarms or alarms[0]['frame']!=old['proposal']['frame']:
            raise ValueError('Wrong reference proposal')
        if len(alarms)>1:
            nxt = alarms[1]
            if not offer or (offer['frame'],offer['risk'],offer['action'])!=(
                    nxt['frame'],nxt['score'],nxt['action']):
                raise ValueError('Missed next proposal')
            pos = (offer['frame']-c['start'])//4
            if wait['actions'][:pos]!=stop['actions'][:pos] or wait['actions'][pos][0]!=offer['frame']:
                raise ValueError('Changed prefix')
        else:
            if offer and offer['frame']!=stop['end']:
                raise ValueError('Unexpected retry')
            if any(wait[k]!=stop[k] for k in ('actions','end','outcome')):
                raise ValueError('Different path without next proposal')
            offer = None
    scores = dict(first=env.wait_score,next=decide(heads['next'],offer)) if rejected else {}
    if expected is not None:
        if expected['rejected']!=rejected:
            raise ValueError('Training decision differs')
        if rejected and (expected['first']!=env.initial or expected['next']!=offer
                         or expected['scores']!=scores or expected['gain']!=wait['end']-stop['end']
                         or expected['delta']!=int(wait['outcome']=='trace_end')-int(stop['outcome']=='trace_end')):
            raise ValueError('Different training outcome')
    row = {k:old[k] for k in ('group','source','episode','start','delay','base','allow','proposal')}
    changed = bool(offer and wait['actions'][pos]!=stop['actions'][pos])
    row.update(stop=summarize(stop),wait=summarize(wait),rejected=rejected,next=offer,
               changed=changed,scores=scores,ms=env.wait_ms,actions=trial['actions'],wait_actions=wait['actions'])
    return row


def shard(name):
    path = OUT/f'eval-{name}.json'
    if path.exists():
        if read(path)['model']!=digest(MODEL):
            raise ValueError('Stale evaluation')
        return
    _,_,models = setup()
    data,plan,frozen = read(MODEL),read(PLAN),read(FROZEN)
    if (data['gate']!=digest(FROZEN) or data['report']!=digest(REPORT)
            or frozen['proposal']!=digest(PLAN) or data['primary']!=MAIN):
        raise ValueError('Changed model reference')
    train = isinstance(name,int)
    student = load(plan,name if train else -1)
    checks = {(r['group'],r['start'],r['delay']):r for r in data['paths']}
    rows = []
    for (ep,c,nets,_),old,ref in zip(cases(name,models),gate_paths(name),references(name),strict=True):
        key = fingerprint(ep)
        ident = (key,c['start'],c['delay'])
        if ((key in groups())!=train or (ident in checks)!=train or
                any(ident!=(r['group'],r['start'],r['delay']) for r in (old,ref))):
            raise ValueError('Changed split or path')
        index = key if train else 'pooled'
        rows.append(evaluate(ep,c,nets,old,ref,student,plan['thresholds'][ARM],
                             frozen['models'][index][PRIMARY],data['models'][index],checks.get(ident)))
    save(path,dict(model=digest(MODEL),paths=rows))
    print(name,len(rows),sum(r['rejected'] for r in rows),sum(r['changed'] for r in rows),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=7)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(shard,[*EXTERNAL,*range(GROUPS)]))
