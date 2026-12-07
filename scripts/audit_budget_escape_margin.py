"""Audit a queue-aware escape margin at the next visible laser activation."""
import argparse

from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from agent.boundary_control import feasible_actions
from agent.forward_model import _point_segment
from agent.replay_hrl import HOLD, PADDING, rebase
from agent.short_planner import VECTORS
from scripts.audit_budget_capture_ties import CAPTURES
from scripts.evaluate_replay_budget import small_search
from scripts.train_replay_hrl import BASE, TRAIN, digest, load_capture


RUNS = Path('runs')
LABELS = [RUNS/'hrl-young-capture-ties-001.json', RUNS/'hrl-young-late-pairs-001.json',
          RUNS/'hrl-young-stay-up-left-001.json']
EXAMPLES = RUNS/'hrl-young-laser-crossing-002.json'


@lru_cache(maxsize=256)
def offsets(queue, horizon, buffered):
    # Axes are first request, escape request, delay combination, time and xy.
    paths = []
    for a in range(9):
        for b in range(9):
            for d1,d2 in ((0,0),(0,1),(1,0),(1,1)):
                n = min(HOLD,horizon)
                moves,tail = queue.advance(a,n,d1)
                later = tail.advance(b,horizon-n,d2)[0] if horizon>n else ()
                sequence = moves+later if buffered else (a,)*n + (b,)*(horizon-n)
                paths.append(VECTORS[list(sequence)])
    steps = np.array(paths).reshape(9,9,4,horizon,2)
    return np.concatenate((np.zeros((9,9,4,1,2)),steps.cumsum(axis=3)),axis=3)


def warning(scene):
    on = min((l.on for l in scene.lasers if 0 < l.on <= 60 and l.off>l.on), default=None)
    if on is None:
        return None, ()
    if int(on)!=on:
        raise ValueError('Expected integer activation frame')
    return int(on), tuple(l for l in scene.lasers if l.on==on and l.off>on)


def margins(scene, queue, on, wave, buffered, actions=None):
    motion = offsets(queue,on,buffered)
    if actions is not None:
        motion = motion[list(actions)]
    points = scene.player + scene.speed*motion
    xmin,xmax,ymin,ymax=scene.bounds
    x,y=points[...,0],points[...,1]
    inside=((x>=xmin-1e-4)&(x<=xmax+1e-4)&(y>=ymin-1e-4)&(y<=ymax+1e-4)).all(axis=-1)
    safe=np.ones(points.shape[:-1],dtype=bool)
    for l in wave:
        gap=_point_segment(points,np.array((l.ax,l.ay)),np.array((l.bx,l.by)))
        safe &= gap > l.width/2 + scene.player_radius + PADDING
    last_unsafe=np.where(safe,-1,np.arange(on+1)).max(axis=-1)
    slack=np.where(inside,on-1-last_unsafe,-1)
    return slack.min(axis=2).max(axis=1).tolist()


def load_labels():
    labels={}
    for p in LABELS:
        for z in json.loads(p.read_text())['rows']:
            if 'stages' in z and z['reason']=='extended':
                stage=z['stages'][str(z['end']-z['frame'])]
                diff=stage['diffs']
            elif z.get('tied60') and 'diff' in z:
                diff=[v if z['top'][0]==8 else -v for v in z['diff']]
            else:
                continue
            key=(z['source'],z['episode'],z['frame'],tuple(z['top']))
            if labels.setdefault(key,diff)!=diff:
                raise AssertionError('Repeated survival label changed')
    return labels


def audit(scene, obs, queue, on, wave):
    buffered=margins(scene,queue,on,wave,True)
    instant=margins(scene,queue,on,wave,False)
    only=replace(scene,circles=(),lasers=wave)
    allowed=feasible_actions(obs,HOLD)
    return dict(on=on,buffered=buffered,instant=instant,allowed=allowed,
                wave_verified=[a for a in allowed if small_search(only,frozenset([queue]),[a],2)[0]],
                all_verified=[a for a in allowed if small_search(scene,frozenset([queue]),[a],2)[0]])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    labels=load_labels()
    sources=json.loads(LABELS[1].read_text())['sources']
    examples=json.loads(EXAMPLES.read_text())['cases']
    case_ids={(c['source'],c['episode']) for c in examples}
    near, ranking, checks=[],[],[]
    for path in [*TRAIN,*CAPTURES]:
        if digest(path)!=sources[str(path)]:
            raise ValueError('Training source changed')
        for ep in load_capture(path,digest(BASE),include_legacy_shadows=path in CAPTURES):
            for f in range(0,ep.end-8,HOLD):
                if len(ep.priors.get(f,()))!=1:
                    continue
                sample=ep.samples[f]
                scene=sample.scene
                on,wave=warning(scene)
                if on is None:
                    continue
                queue,=ep.priors[f]
                if on<=8 and (ep.source,ep.number) not in case_ids:
                    near.append(dict(source=ep.source,episode=ep.number,frame=f,
                                     **audit(scene,sample.observation,queue,on,wave)))
            for (s,e,f,top),diff in labels.items():
                if (s,e)!=(ep.source,ep.number):
                    continue
                on,wave=warning(ep.samples[f].scene)
                row=dict(source=s,episode=e,frame=f,top=top,diffs=diff,on=on,
                         discovery=(s,e) in case_ids)
                if on is not None:
                    queue,=ep.priors[f]
                    for k,use_queue in [('buffered',True),('instant',False)]:
                        vals=margins(ep.samples[f].scene,queue,on,wave,use_queue)
                        row[k]=[vals[a] for a in top]
                ranking.append(row)
            for c in examples:
                if (ep.source,ep.number)!=(c['source'],c['episode']):
                    continue
                for trial in c['trials']:
                    f=296
                    history=trial['trace']
                    queue,=ep.priors[260]
                    for row in history:
                        if 260<row['frame']<=f and (row['frame']-1)%HOLD==0:
                            _,queue=queue.advance(row['request'],HOLD,trial['delay'])
                    endpoint=next(z for z in history if z['frame']==f)
                    scene=replace(ep.samples[f].scene,player=tuple(endpoint['position']))

                    obs=rebase(ep.samples[f].observation,scene.player)
                    on,wave=warning(scene)
                    result=audit(scene,obs,queue,on,wave)
                    if result['all_verified']!=trial['pre_activation_check']['full']:
                        raise AssertionError('Discovery control changed')
                    checks.append(dict(source=ep.source,delay=trial['delay'],action=trial['action'],**result))
    with out.open('x') as stream:
        json.dump(dict(sources=sources,labels={str(p):digest(p) for p in LABELS},near=near,
                       ranking=ranking,checks=checks),stream,allow_nan=False,indent=2)


if __name__=='__main__':
    main()


