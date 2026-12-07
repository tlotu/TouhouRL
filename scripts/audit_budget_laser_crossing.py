"""Replay two frame-260 forks and measure their geometry through laser activation."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from agent.boundary_control import feasible_actions
from agent.forward_model import _point_segment
from agent.replay_hrl import PADDING, ReplayWorker, rebase
from agent.short_planner import HOLD, VECTORS
from scripts.correct_budget_ranker import PREVIOUS, load_student, verified_directions
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_continuation import student_env
from scripts.train_budget_groups import short_set
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


REFERENCE = Path('runs/hrl-young-stay-up-left-001.json')
ROOT = 260


def beam_geometry(scene):
    return np.array([(l.ax,l.ay,l.bx,l.by,l.width) for l in scene.lasers])


def measure(frame, position, ep, geometry, activation, nearest):
    sample_frame = frame - frame % 2
    scene = ep.samples[sample_frame].scene
    current = beam_geometry(scene)
    if current.shape != geometry.shape or not np.allclose(current, geometry, atol=1e-4, rtol=0):
        raise AssertionError('Laser geometry or order changed during the audit')
    for laser, on in zip(scene.lasers, activation):
        if laser.on != max(0, on-sample_frame):
            raise AssertionError('Laser schedule changed')
    gaps = _point_segment(position, current[:, :2], current[:, 2:4]) - current[:, 4]/2 - scene.player_radius
    a = current[nearest,:2]
    axis = current[nearest,2:4] - a
    rel = position - a
    signed = (axis[0]*rel[1] - axis[1]*rel[0]) / np.linalg.norm(axis)
    active = [g for g,l in zip(gaps,scene.lasers) if l.on <= frame-sample_frame < l.off]
    return dict(frame=frame, position=position.tolist(), nearest_root_gap=float(gaps[nearest]),
                nearest_root_side=float(signed), active_gap=float(min(active)) if active else None,
                wave_gap={str(on):float(gaps[activation==on].min()) for on in np.unique(activation)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    out=parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    ref=json.loads(REFERENCE.read_text())
    parent=json.loads((PREVIOUS/'report.json').read_text())
    if digest(BASE)!=parent['sources'][str(BASE)]:
        raise ValueError('Base checkpoint changed')
    torch.set_num_threads(1)
    student=load_student(PREVIOUS,parent['pooled']['checkpoint'],ref['student_sha256'],parent['pooled']['inputs'])
    backend=PPOBackend.__new__(PPOBackend)
    backend.model=PPO.load(BASE,device='cpu')
    worker=ReplayWorker(backend.action_logits,prune_failed=True)
    roots=[z for z in ref['rows'] if z['frame']==ROOT and z['category']=='up_left']
    if len(roots)!=2:
        raise ValueError('Expected two discovery forks')
    cases=[]
    for z in roots:
        path=Path(z['source'])
        if digest(path)!=ref['sources'][str(path)]:
            raise ValueError('Capture changed')
        episodes=load_capture(path,digest(BASE),include_legacy_shadows=True)
        i,= [i for i,e in enumerate(episodes) if e.number==z['episode']]
        ep=episodes[i]
        scene=ep.samples[ROOT].scene
        geometry=beam_geometry(scene)
        activation=np.array([ROOT+int(l.on) for l in scene.lasers])
        nearest=int(np.argmin(_point_segment(scene.player,geometry[:,:2],geometry[:,2:4])-geometry[:,4]/2))
        until=int(activation.max())+12
        case=dict(source=str(path),episode=ep.number,nearest=nearest,nearest_on=int(activation[nearest]),
                  geometry=geometry.tolist(),activation=activation.tolist(),trials=[])
        for action in (0,8):
            for delay in (0,1):
                anchor=CoverageEnv(episodes,worker,verify=True)
                anchor.reset(seed=0,options=dict(episode=i,frame=ROOT,delay=0))
                env=student_env(anchor,delay,student)
                env.choices,_=small_search(env.scene,env.belief,[action],2)
                trace=[measure(ROOT,env.position,ep,geometry,activation,nearest)]
                check = {}
                while True:
                    start=env.frame
                    if start == int(activation[nearest])-6:
                        obs=rebase(ep.samples[start].observation,env.position)
                        allowed=feasible_actions(obs,HOLD)
                        without=replace(env.scene,lasers=tuple(l for j,l in enumerate(env.scene.lasers) if j!=nearest))
                        for name,variant in [('full',env.scene),('omit_root_nearest',without)]:
                            check[name]=[a for a in allowed if small_search(variant,env.belief,[a],2)[0]]
                    position=env.position.copy()
                    if env.choices:
                        request=env.choices[0].route.actions[0]
                        motions,_=env.buffer.advance(request,HOLD,delay)
                    _,_,done,_,info=env.step(0)
                    for j in range(env.frame-start):
                        position=position+scene.speed*VECTORS[motions[j]]
                        if start+j+1<=until:
                            entry=measure(start+j+1,position,ep,geometry,activation,nearest)
                            trace.append(dict(request=request,applied=motions[j],**entry))
                    if not np.allclose(position,env.position,rtol=0,atol=1e-7):
                        raise AssertionError('Reconstructed per-frame movement differs')
                    if done:
                        break
                expected=z['trials'][str(action)][delay]
                if (env.frame-ROOT,info['outcome'])!=(expected['frames'],expected['outcome']):
                    raise AssertionError('Continuation changed')
                result=dict(action=action,delay=delay,end=env.frame,outcome=info['outcome'],trace=trace,pre_activation_check=check)
                if info['outcome']=='no_verified_route':
                    obs=rebase(ep.samples[env.frame].observation,env.position)
                    result.update(stop_top=env.audit[-1]['shortlist'],stop_short=short_set(env,obs),
                                  stop_wide=sorted(verified_directions(env,obs)))
                case['trials'].append(result)
        cases.append(case)
    with out.open('x') as f:
        json.dump(dict(reference_sha256=digest(REFERENCE),root=ROOT,padding=PADDING,cases=cases),f,indent=2,allow_nan=False)


if __name__=='__main__':
    main()

