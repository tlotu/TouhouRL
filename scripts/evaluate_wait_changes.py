"""Replay the joint decision before the next search under the original limits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns

from scripts.collect_wait_changes import (
    ARM, FROZEN as GATE, GROUPS, MODEL, OUT, PLAN, PRIMARY, PRIOR,
    digest, groups, load, read, save, setup,
)
from scripts.distill_wait_changes import FROZEN, MAIN, decision
from scripts.evaluate_early_gate import summarize
from scripts.evaluate_preventive_wait import (
    EXTERNAL, anchor_at, cases, event, fingerprint, gate_paths, intervene,
    prepare, profiled, references, rollout, score,
)


REPORT = PRIOR/'report.json'


def policy(nets,student,threshold,gate,model,predict=decision):
    class Joint(profiled(nets,3,5)):
        initial = retry = value = head_ms = None
        closed = False
        predictions = 0

        def _search_pair(self,top,details):
            if not self.closed:
                self.predictions += 1
                offer = event(self,student,threshold)
                if offer is not None:
                    if self.initial is None:
                        self.initial = offer
                        self.closed = score(gate,offer['inputs'])>0
                    else:
                        self.retry = offer
                        self.closed = True
                        start = perf_counter_ns()
                        self.value = predict(model,self.initial,offer)
                        self.head_ms = (perf_counter_ns()-start)*1e-6
                    if self.closed and (self.retry is None or self.value>0):
                        return intervene(self,offer['action'],details)
            return super()._search_pair(top,details)
    return Joint


def validate(env,result,previous,old,ref,heads,predict=decision,main=MAIN):
    offer = previous['next']
    if offer is not None:
        if env.retry!=offer:
            raise ValueError('Changed second proposal')
    elif env.retry and (env.retry['frame']!=previous['stop']['end'] or env.choices):
        raise ValueError('Unexpected retry')
    scores = {m:predict(head,env.initial,offer,m) for m,head in heads.items()}
    if offer is not None and scores[main]!=env.value:
        raise ValueError('Different head score')
    take = offer is not None and scores[main]>0
    selected = previous['wait' if take else 'stop']
    actions = previous['wait_actions'] if take else old['actions']
    if summarize(result)!=selected or result['actions']!=actions:
        raise ValueError('Executed trajectory differs from frozen branch')
    if not take and any(result[k]!=v for k,v in ref[old['executed']].items()
                        if k in ('actions','end','outcome','peak','decisions')):
        raise ValueError('Stop reference differs')
    if env.retry and not previous['rejected']:
        raise ValueError('Tried again after admission')
    return dict(scores=scores,ms=env.head_ms,predictions=env.predictions,
                tried=take,actions=result['actions'],result=selected)


def prior_paths(name):
    path = PRIOR/f'eval-{name}.json'
    report = read(REPORT)
    if report['model']!=digest(MODEL) or digest(path)!=report['files'][path.name]:
        raise ValueError('Changed wait reference')
    return read(path)['paths']


def shard(name,frozen=FROZEN,main=MAIN,predict=decision):
    path = frozen.parent/f'eval-{name}.json'
    if path.exists():
        if read(path)['frozen']!=digest(frozen):
            raise ValueError('Stale results')
        return
    worker,parent,models = setup()
    data,old_gate,plan = read(frozen),read(GATE),read(PLAN)
    if (data['prior']!=digest(MODEL) or read(MODEL)['gate']!=digest(GATE)
            or old_gate['proposal']!=digest(PLAN) or data['main']!=main):
        raise ValueError('Stale dependencies')
    train = isinstance(name,int)
    student = load(plan,name if train else -1)
    rows = []
    for (ep,c,nets,_),old,ref,prior in zip(cases(name,models),gate_paths(name),
                                         references(name),prior_paths(name),strict=True):
        key = fingerprint(ep)
        if ((key in groups())!=train or any((r['group'],r['start'],r['delay'])!=(key,c['start'],c['delay'])
                                           for r in (old,ref,prior))):
            raise ValueError('Different path or split')
        index = key if train else 'pooled'
        heads = data['models'][index]
        cls = policy(nets,student,plan['thresholds'][ARM],old_gate['models'][index][PRIMARY],heads[main],predict)
        env,result = rollout(anchor_at(ep,worker,c),parent,cls,c['delay'],old)
        row = validate(env,result,prior,old,ref,heads,predict,main)
        rows.append(dict(group=key,start=c['start'],delay=c['delay'],**row))
    save(path,dict(frozen=digest(frozen),reference=digest(REPORT),paths=rows))
    print(name,len(rows),sum(r['tried'] for r in rows),flush=True)


if __name__=='__main__':
    from functools import partial
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=7)
    parser.add_argument('--cross',action='store_true')
    args = parser.parse_args()
    evaluate = shard
    if args.cross:
        from scripts import distill_cross_wait as cross
        evaluate = partial(shard,frozen=cross.FROZEN,main=cross.MAIN,predict=cross.decision)
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(evaluate,[*EXTERNAL,*range(GROUPS)]))
