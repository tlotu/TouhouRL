"""Replay the first-observation exception and verify the exact action sequence."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from scripts.distill_reopen_wait import (
    CROSS, FROZEN, LABELS, MAIN, MODEL, MODES, OUT, digest, exceptions, read, save,
)
from scripts.evaluate_preventive_wait import policy
from scripts.evaluate_wait_changes import (
    ARM, EXTERNAL, GATE, GROUPS, PLAN, PRIMARY, REPORT, anchor_at, cases, fingerprint,
    gate_paths, groups, load, prior_paths, rollout, setup, summarize,
)
from scripts.report_preventive_wait import waiting


def verify(env,trial,old,prior,heads):
    terminal = bool(env.initial and not old['proposal'])
    if terminal and (env.choices or env.initial['frame']!=trial['end'] or env.retry or prior['rejected']):
        raise ValueError('Invalid terminal alarm')
    if not terminal and env.wait_score!=prior['scores'].get('first'):
        raise ValueError('Changed original decision')
    scores = {}
    stopped = prior['rejected'] and not waiting(prior,'first')
    if stopped:
        scores = exceptions(heads,env.initial,prior['next'])
        if scores[MAIN]!=env.exception:
            raise ValueError('Different exception score')
    elif env.exception is not None and not terminal:
        raise ValueError('Overrode a frozen action')
    elif prior['rejected']:
        scores = dict.fromkeys(MODES,env.wait_score)
    take = waiting(dict(prior,scores=scores),MAIN)
    expected = prior['wait' if take else 'stop']
    actions = prior['wait_actions'] if take else old['actions']
    if trial['actions']!=actions or summarize(trial)!=expected:
        raise ValueError('Changed selected branch')
    if not stopped and trial['actions']!=prior['actions']:
        raise ValueError('Previously accepted trajectory changed')
    if take and prior['next']:
        if env.retry!=prior['next']:
            raise ValueError('Unexpected second proposal')
    elif env.retry and (not take or env.choices or env.retry['frame']!=expected['end']):
        raise ValueError('Unexpected retry')
    extra = 0
    if prior['rejected']:
        initial_calls = 1+(env.initial['frame']-prior['start'])//4
        extra = env.predictions-initial_calls
        if extra<0 or (not take and extra) or (take and prior['next'] and
                extra!=(prior['next']['frame']-env.initial['frame'])//4):
            raise ValueError('Invalid prediction count')
    return dict(scores=scores,eligible=stopped,reopened=stopped and take,ms=env.exception_ms,
                terminal_score=env.exception if terminal else None,
                predictions=env.predictions,extra=extra,result=expected,actions=trial['actions'])


def shard(name):
    path = OUT/f'eval-{name}.json'
    if path.exists():
        if read(path)['frozen']!=digest(FROZEN):
            raise ValueError('Stale evaluation')
        return
    worker,parent,models = setup()
    plan,gate,wait,data = map(read,(PLAN,GATE,MODEL,FROZEN))
    if (data['prior']!=digest(MODEL) or data['labels']!=digest(LABELS) or data['cross']!=digest(CROSS)
            or data['main']!=MAIN or wait['gate']!=digest(GATE) or gate['proposal']!=digest(PLAN)):
        raise ValueError('Stale dependencies')
    train = isinstance(name,int)
    student = load(plan,name if train else -1)
    rows = []
    for (ep,c,nets,_),old,prior in zip(cases(name,models),gate_paths(name),prior_paths(name),strict=True):
        key = fingerprint(ep)
        if ((key in groups())!=train or any((r['group'],r['start'],r['delay'])!=(key,c['start'],c['delay'])
                                           for r in (old,prior)) or (not train and key in data['models'])):
            raise ValueError('Different path or split')
        index = key if train else 'pooled'
        heads = data['models'][index]
        cls = policy(nets,student,plan['thresholds'][ARM],gate['models'][index][PRIMARY],
                     wait['models'][index]['first'],heads[MAIN])
        env,result = rollout(anchor_at(ep,worker,c),parent,cls,c['delay'],old)
        row = verify(env,result,old,prior,heads)
        rows.append(dict(group=key,start=c['start'],delay=c['delay'],**row))
    save(path,dict(frozen=digest(FROZEN),reference=digest(REPORT),paths=rows))
    print(name,len(rows),sum(r['reopened'] for r in rows),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=9)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(shard,[*EXTERNAL,*range(GROUPS)]))
