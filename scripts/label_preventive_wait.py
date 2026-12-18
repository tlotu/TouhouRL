"""Compare stopping and taking exactly the next preventive proposal."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.evaluate_early_gate import (
    ARM, FROZEN, GROUPS, OUT as GATE, PLAN, PRIMARY, anchor_at, cases, digest, features,
    groups, intervene, load, predict, prepare, profiled, read, references, save, score, setup,
)
from scripts.label_early_gate import branch, first, student_policy
from scripts.report_early_gate import completed


REPORT = GATE/'report.json'
OUT = GATE/'wait-001'


def gate_paths(name):
    report = read(REPORT)
    path = GATE/f'eval-{name}.json'
    if report['frozen']!=digest(FROZEN) or digest(path)!=report['files'][path.name]:
        raise ValueError('Changed gate reference')
    return read(path)['paths']


def event(env,student,threshold):
    ranking = env.full_ranking[:5]
    risk,action = predict(student,env.student_input,ranking)
    if risk<threshold:
        return None
    x = features(env.student_input,ranking,action,risk)
    return dict(frame=env.frame,risk=risk,action=action,inputs=x.tolist())


def after_rejection(models,student,threshold,frame,events):
    class Waiting(profiled(models,3,5)):
        def _search_pair(self,top,details):
            if self.frame>frame and not events:
                nxt = event(self,student,threshold)
                if nxt:
                    events.append(nxt)
                    return intervene(self,nxt['action'],details)
            return super()._search_pair(top,details)
    return Waiting


def compare(stop,wait,nxt,frame):
    if nxt and nxt['frame']<=frame:
        raise ValueError('Retried on the same hold')
    terminal = bool(nxt and nxt['frame']==stop['end'])
    if terminal:
        nxt = None
    if nxt:
        idx = (nxt['frame']-frame)//4
        if (wait['actions'][:idx]!=stop['actions'][:idx] or
                wait['actions'][idx][0]!=nxt['frame'] or stop['actions'][idx][0]!=nxt['frame']):
            raise ValueError('Changed prefix before retry')
    elif any(wait[k]!=stop[k] for k in ('actions','end','outcome')):
        raise ValueError('Unexpected change without retry')
    return dict(stop=stop,wait=wait,next=nxt,terminal=terminal,gain=wait['end']-stop['end'],
                delta=completed(wait)-completed(stop))


def collect(i):
    path = OUT/f'labels-{i}.json'
    if path.exists():
        if read(path)['report']!=digest(REPORT):
            raise ValueError('Stale labels')
        return
    worker,parent,models = setup()
    plan,frozen = read(PLAN),read(FROZEN)
    key = groups()[i]
    source = GATE/f'labels-{i}.json'
    if frozen['files'][source.name]!=digest(source) or frozen['proposal']!=digest(PLAN):
        raise ValueError('Changed teacher data')
    archive = read(source)
    threshold = plan['thresholds'][ARM]
    student = load(plan,i)
    head = frozen['models'][key][PRIMARY]
    states = {}
    for (ep,c,nets,_),ref,old,visit in zip(cases(i,models),references(i),gate_paths(i),archive['paths'],strict=True):
        if (old['group'],visit['start'],visit['delay'])!=(key,c['start'],c['delay']):
            raise ValueError('Incorrect episode')
        idx = visit['state']
        if idx is None or idx in states:
            continue
        root = archive['states'][idx]
        cls = student_policy(nets,student,threshold)
        env = prepare(anchor_at(ep,worker,c),parent,None,c['delay'],env_class=cls)
        if not first(env,ref) or env.position.tolist()!=root['position']:
            raise ValueError('Different proposal state')
        np.testing.assert_array_equal(env.student_input,root['x'])
        initial = event(env,student,threshold)
        if (any(old['event'][k]!=v for k,v in initial.items()) or
                old['event']['value']!=score(head,initial['inputs'])):
            raise ValueError('Different first gate input')
        trials = []
        for lag in (0,1):
            events = []
            continuation = after_rejection(nets,student,threshold,env.frame,events)
            wait = branch(env,continuation,lag,False)
            stop = root['trials'][lag]['keep']
            trials.append(compare(stop,wait,events[0] if events else None,env.frame))
        states[idx] = dict(first=initial,rejected=old['event']['value']<=0,trials=trials)
    if len(states)!=len(archive['states']):
        raise ValueError('Missing training states')
    ordered = [states[j] for j in range(len(states))]
    save(path,dict(report=digest(REPORT),group=key,source=digest(source),states=ordered,paths=archive['paths']))
    print(i,[(s['rejected'],[t['gain'] for t in s['trials']]) for s in ordered],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=7)
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(collect,range(GROUPS)))
