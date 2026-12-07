"""Audit stay versus up-left on episodes outside the two discovery episodes."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from agent.boundary_control import feasible_actions
from agent.budget_ranker import direction_features
from agent.forward_model import _point_segment
from agent.replay_hrl import HOLD, ReplayWorker, rebase
from scripts.audit_budget_capture_ties import CAPTURES
from scripts.audit_budget_extended_ties import run_direction
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.train_budget_continuation import student_env
from scripts.train_replay_hrl import BASE, TRAIN, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


REFERENCE = Path('runs/hrl-young-late-pairs-001.json')


def context(scene, queue):
    x,y = scene.player
    xmin,xmax,ymin,ymax = scene.bounds
    active, warnings = [], []
    point = np.asarray(scene.player)
    for laser in scene.lasers:
        if laser.off <= 0 or laser.off <= laser.on:
            continue
        gap = float(_point_segment(point, np.array([laser.ax,laser.ay]), np.array([laser.bx,laser.by]))
                    - laser.width/2 - scene.player_radius)
        if laser.on <= 0:
            active.append(gap)
        else:
            warnings.append((laser.on, gap))
    return dict(left=x-xmin, right=xmax-x, top=y-ymin, bottom=ymax-y,
                active=len(active), active_gap=min(active, default=None),
                warning_on=min((t for t,_ in warnings), default=None),
                warning_gap=min((g for _,g in warnings), default=None), queue=asdict(queue))


def outcome(v):
    if min(v)>=32:
        return 'up_left'
    if max(v)<=-32:
        return 'stay'
    if v[0]*v[1]<0:
        return 'reversal'
    return 'no_clear_preference'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    path=parser.parse_args().output
    if path.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    ref=json.loads(REFERENCE.read_text())
    parent=json.loads((PREVIOUS/'report.json').read_text())['pooled']
    model=load_student(PREVIOUS,parent['checkpoint'],ref['student_sha256'],parent['inputs'])
    backend=PPOBackend.__new__(PPOBackend)
    backend.model=PPO.load(BASE,device='cpu')
    worker=ReplayWorker(backend.action_logits,prune_failed=True)
    discovery={(z['source'],z['episode']):z for z in ref['rows']
               if set(z['top'])=={0,8} and 'endpoint_group' in z}
    if len(discovery)!=2 or digest(BASE)!=ref['base_sha256']:
        raise AssertionError('Discovery inputs changed')
    rows, scans, controls = [], [], []
    for cap in [*TRAIN,*CAPTURES]:
        if digest(cap)!=ref['sources'][str(cap)]:
            raise AssertionError('Capture changed')
        episodes=load_capture(cap,digest(BASE),include_legacy_shadows=cap in CAPTURES)
        for i,ep in enumerate(episodes):
            if (ep.source,ep.number) in discovery:
                z=discovery[ep.source,ep.number]
                f=z['frame']
                controls.append(dict(source=ep.source,episode=ep.number,frame=f,
                                     context=context(ep.samples[f].scene,next(iter(ep.priors[f])))))
                continue
            picks={}
            counts=Counter()
            for frame in range(0,ep.end-91,HOLD):
                counts['scheduled']+=1
                belief=ep.priors.get(frame,())
                if len(belief)!=1:
                    continue
                counts['calibrated']+=1
                sample=ep.samples[frame]
                obs=rebase(sample.observation,np.asarray(sample.scene.player))
                x=direction_features(sample.scene,obs,belief,worker.logits(obs))
                with torch.inference_mode():
                    scores=model(torch.from_numpy(x)).numpy()
                top=sorted(feasible_actions(obs,HOLD),key=lambda a:(-scores[a],a))[:2]
                if set(top)!={0,8}:
                    continue
                counts['matched']+=1
                # Select at most one matching state per 32-frame time block, without outcomes.
                block=frame//32
                distance=abs(frame-(32*block+16))
                if block not in picks or (distance,frame)<picks[block][:2]:
                    picks[block]=(distance,frame,top)
            scans.append(dict(source=ep.source,episode=ep.number,counts=counts,selected=len(picks)))
            for _,frame,top in sorted(picks.values()):
                anchor=CoverageEnv(episodes,worker,verify=True)
                anchor.reset(seed=0,options=dict(episode=i,frame=frame,delay=0))
                root=student_env(anchor,0,model)
                if root.audit[-1]['shortlist']!=top:
                    raise AssertionError('Shortlist drift')
                trials={a:[run_direction(root,a,d,ep.end-frame) for d in (0,1)] for a in (0,8)}
                row=dict(source=ep.source,episode=ep.number,frame=frame,top=top,end=ep.end,
                         context=context(root.scene,root.buffer),trials=trials)
                if any(v is None for b in trials.values() for v in b):
                    row['category']='not_both_verified'
                else:
                    row['diff']=[b['frames']-a['frames'] for a,b in zip(trials[0],trials[8])]
                    row['tied60']=all(v['frames']>=60 for b in trials.values() for v in b)
                    row['category']=outcome(row['diff'])
                    row['signature']=str((ep.source,ep.number,tuple((frame+v['frames'],v['outcome'])
                                          for a in (0,8) for v in trials[a])))
                rows.append(row)
            print(cap.name,ep.number,counts['matched'],len(picks),flush=True)
    signatures=Counter(z['signature'] for z in rows if 'signature' in z)
    for z in rows:
        if 'signature' in z:
            z['weight']=1/signatures[z['signature']]
    with path.open('x') as stream:
        json.dump(dict(reference_sha256=digest(REFERENCE),student_sha256=parent['sha256'],sources=ref['sources'],
                       discovery=controls,scans=scans,rows=rows),stream,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
