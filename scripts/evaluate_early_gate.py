"""Replay a frozen gate before verification and audit the chosen branch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns

from scripts.distill_early_gate import (
    ARM, FROZEN, OUT, PLAN, PRIMARY, REPORT, decide, digest, features,
    groups, read, references, save, score,
)
from scripts.evaluate_early_route import (
    EXTERNAL, GROUPS, anchor_at, cases, check, fingerprint, intervene, load,
    predict, prepare, profiled, run, setup,
)


def gated_policy(models,student,threshold,head):
    class Guard(profiled(models,3,5)):
        gate_event = None

        def _search_pair(self,top,details):
            if self.gate_event is None:
                ranking = self.full_ranking[:5]
                risk,action = predict(student,self.student_input,ranking)
                if risk>=threshold:
                    start = perf_counter_ns()
                    x = features(self.student_input,ranking,action,risk)
                    value = score(head,x)
                    ms = (perf_counter_ns()-start)*1e-6
                    self.gate_event = dict(frame=self.frame,risk=risk,action=action,inputs=x.tolist(),
                                           value=value,ms=ms)
                    if value>0:
                        return intervene(self,action,details)
            return super()._search_pair(top,details)
    return Guard


def summarize(r):
    return {k:r[k] for k in ('end','frames','outcome','decisions','edges','peak','margin_contact')}


def verify(env,ref,heads,expected):
    result = run(env)
    for d in env.audit:
        check(d)
    event,proposal = env.gate_event,ref[ARM]['trigger']
    if proposal:
        if not event or (event['frame'],event['action'],event['risk'])!=(
                proposal['frame'],proposal['action'],proposal['score']):
            raise ValueError('First proposal changed')
    elif bool(event)!=ref[ARM]['terminal_attempt']:
        raise ValueError('Changed terminal attempt')
    scores = decide(heads,event['inputs']) if event else {}
    if event and event['value']!=scores[PRIMARY]:
        raise ValueError('Different gate execution')
    if expected is not None and proposal:
        if event['inputs']!=expected['inputs'] or scores!=expected['scores']:
            raise ValueError('Different training input or score')
    choice = ARM if scores.get(PRIMARY,0)>0 else 'base'
    result['margin_contact'] = env.padded_contact
    if any(v!=ref[choice][k] for k,v in result.items()):
        raise ValueError('Actual trajectory differs from selected branch')
    if not proposal and ref[ARM]['actions']!=ref['base']['actions']:
        raise ValueError('Unexpected intervention')
    row = {k:ref[k] for k in ('group','source','episode','start','delay')}
    row.update(base=summarize(ref['base']),allow=summarize(ref[ARM]),event=event,
               proposal=proposal,scores=scores,executed=choice,actions=result['actions'])
    return row


def shard(name):
    path = OUT/f'eval-{name}.json'
    if path.exists():
        if read(path)['frozen']!=digest(FROZEN):
            raise ValueError('Stale gate replay')
        return
    worker,parent,models = setup()
    plan,frozen = read(PLAN),read(FROZEN)
    if (frozen['proposal']!=digest(PLAN) or frozen['reference']!=digest(REPORT)
            or frozen['primary']!=PRIMARY):
        raise ValueError('Changed gate configuration')
    train = isinstance(name,int)
    student = load(plan,name if train else -1)
    expected = {(r['group'],r['start'],r['delay']):r for r in frozen['paths']}
    rows = []
    for (ep,c,nets,_),ref in zip(cases(name,models),references(name),strict=True):
        key = fingerprint(ep)
        ident = (key,c['start'],c['delay'])
        if ((key in groups())!=train or (ident in expected)!=train
                or ident!=(ref['group'],ref['start'],ref['delay'])):
            raise ValueError('Changed evaluation split')
        heads = frozen['models'][key if train else 'pooled']
        cls = gated_policy(nets,student,plan['thresholds'][ARM],heads[PRIMARY])
        env = prepare(anchor_at(ep,worker,c),parent,None,c['delay'],env_class=cls)
        rows.append(verify(env,ref,heads,expected.get(ident)))
    save(path,dict(frozen=digest(FROZEN),paths=rows))
    print(name,len(rows),sum(r['executed']==ARM for r in rows),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=7)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(shard,[*EXTERNAL,*range(GROUPS)]))
