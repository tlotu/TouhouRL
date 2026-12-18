"""Distill a completion-loss veto for an already reopened proposal."""
from collections import Counter

import numpy as np

from agent.short_planner import VECTORS
from scripts.distill_cross_wait import full_features, weighted_ridge, weights
from scripts.label_retry_risk import (
    LABELS, MAIN as PRIOR, OUT, REOPEN, digest, path_for, read, save, score, tasks,
)


FROZEN = OUT/'frozen.json'
MAIN = 'risk'
MODES = (MAIN,'active','matched','joint','all_safe')


def features(a,b,obs,mode=MAIN):
    joint = full_features(a,b)
    if mode=='joint':
        return joint
    heading = VECTORS[b['action']]
    v = np.asarray(obs['motion'])
    q = np.asarray(obs['queue'])
    return np.concatenate((joint,heading,v,q,obs['gaps'],obs['leader'],
                           [v@heading,q[:2]@heading,q[4:6]@heading,np.linalg.norm(v-q[2:4])]))


def target(row,mode=MAIN):
    trials = row['trials']
    if mode=='matched':
        trials = [trials[row['lag']]]
    if any(t['delta']<0 for t in trials):
        return 1
    if any(t['delta']>0 for t in trials) or mode=='all_safe':
        return -1
    return 0


def gather():
    data,reopen = read(LABELS),read(REOPEN)
    if reopen['labels']!=digest(LABELS):
        raise ValueError('Changed stop labels')
    expected = {(i,d) for i,s in enumerate(data['states'])
                for d,t in enumerate(s['trials']) if t['next']}
    rows,files = [],{}
    for task in tasks(data):
        path = path_for(task)
        shard = read(path)
        if shard['reopen']!=digest(REOPEN) or shard['indices']!=task[2]:
            raise ValueError('Changed teacher')
        files[path.name] = digest(path)
        for r in shard['rows']:
            j,d = r['index'],r['lag']
            expected.remove((j,d))
            s = data['states'][j]
            head = reopen['models'][s['group']][PRIOR]
            if (s['group']!=r['group'] or s['first']!=r['first'] or s['trials'][d]['next']!=r['retry']
                    or score(head,s['first']['inputs'])!=r['value'] or len(r['trials'])!=2
                    or any(r['trials'][d][k]!=s['trials'][d][k] for k in ('stop','wait','gain','delta'))):
                raise ValueError('Mismatched decision or replay')
            rows.append(r)
    if expected:
        raise ValueError('Missing retries')
    return rows,files,data['keys']


def examples(rows,mode):
    unique = {}
    for r in rows:
        if mode=='active' and r['value']<=0:
            continue
        x = features(r['first'],r['retry'],r['obs'],mode)
        key = r['group'],tuple(x)
        y = target(r,mode)
        if y and (key not in unique or y>unique[key]):
            unique[key] = y
    return [(g,x,y) for (g,x),y in unique.items()]


def fit(excluded,examples):
    train = [(g,x,y) for g,x,y in examples if g!=excluded]
    w = weights([(g,y,1) for g,x,y in train])
    return weighted_ridge(np.stack([x for g,x,y in train]),np.array([y for g,x,y in train]),
                          w,len({g for g,x,y in train}))


def describe(rows):
    x = {(r['group'],tuple(features(r['first'],r['retry'],r['obs']))) for r in rows}
    return dict(states=len(rows),unique=len(x),pending=sum(r['obs']['queue'][-1]>0 for r in rows),
                losses=sum(target(r)>0 for r in rows),rescues=sum(target(r)<0 for r in rows),
                loss_groups=len({r['group'] for r in rows if target(r)>0}),
                new_losses=sum(target(r)>0 and target(r,'matched')<=0 for r in rows),
                conflicts=sum({t['delta'] for t in r['trials']}=={-1,1} for r in rows))


def main():
    rows,files,keys = gather()
    by_mode = {m:examples(rows,m) for m in MODES}
    models = {g:{m:fit(g,by_mode[m]) for m in MODES} for g in [*keys,'pooled']}
    held = []
    for r in rows:
        if r['value']<=0:
            continue
        scores = {m:score(models[r['group']][m],features(r['first'],r['retry'],r['obs'],m))
                  for m in MODES}
        held.append(dict(index=r['index'],group=r['group'],lag=r['lag'],label=target(r),
                         matched=target(r,'matched'),scores=scores))
    stats = dict(all=describe(rows),active=describe([r for r in rows if r['value']>0]))
    checks = {m:dict(blocked=sum(r['scores'][m]>0 and r['label']==1 for r in held),
                     kept=sum(r['scores'][m]<=0 and r['label']==-1 for r in held),
                     matched_blocked=sum(r['scores'][m]>0 and r['matched']==1 for r in held),
                     matched_kept=sum(r['scores'][m]<=0 and r['matched']==-1 for r in held)) for m in MODES}
    print(stats,checks,models['pooled'][MAIN]['rows'])
    save(FROZEN,dict(reopen=digest(REOPEN),files=files,stats=stats,checks=checks,held=held,
         main=MAIN,models=models,protocol='Veto only a reopened second proposal. Any future delay '
         'losing a completion overrides rescue. Safe rescues are negative, ties omitted. Deduplicate '
         'within recording, balance signs and recordings, unit ridge. Strict positive veto. '
         'Active trains on reopened roots only. Matched uses the prefix delay. Joint drops extra '
         'observations. All_safe includes ties as negative.'))


if __name__=='__main__':
    main()
