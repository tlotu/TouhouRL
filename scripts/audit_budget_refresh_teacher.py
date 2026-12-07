"""Compare static and refreshed replanning under a common branch expansion cap."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from agent.direction_buffer import DirectionBuffer
from agent.forward_model import ForwardModel
from agent.replay_hrl import PADDING
from agent.short_planner import (ANGLES, HOLD, Route, SearchBudget, TTC_WEIGHT, VECTORS,
                                 _leaf_ttc, _score, plan)
from agent.swept_collision import SweptCollision
from scripts.audit_budget_capture_ties import CAPTURES
from scripts.train_replay_hrl import digest, load_capture


WIDTH, HORIZON = 72, 60
HOLDS = HORIZON // HOLD
# Forced first action: one initial parent, then one, at most nine, then at most WIDTH.
CAP = 9 * (1 + 1 + 9 + (HOLDS-3)*WIDTH)


def project(scene, t):
    return replace(scene,circles=tuple(replace(c,x=c.x+t*c.vx,y=c.y+t*c.vy) for c in scene.circles),
                   lasers=tuple(replace(l,on=max(0,l.on-t),off=l.off-t) for l in scene.lasers if l.off>t))


def branch(ep, row, index, delay, mode):
    start = row['frame']
    root = ep.samples[start].scene
    def actual(t):
        scene = ep.samples[start+t-t%2].scene
        return replace(scene,player_radius=scene.player_radius+PADDING)
    requested,applied,pending = row['queue']
    queue = DirectionBuffer(requested,applied,tuple(pending))
    point = np.asarray(row['position'])
    heading, turn, gap, t = requested, 0., 24., 0
    log = []
    original = row['routes'][delay][index]
    checked = original['checked'] if mode=='once' else 0
    reason = 'horizon'
    for i in range(HOLDS):
        if mode=='once':
            if i >= len(original['actions']):
                reason = 'route_end'
                break
            action = original['actions'][i]
        else:
            source = actual(t) if mode.startswith('fresh') else project(actual(0),t)
            allowance = (i+1)*(CAP//HOLDS)-checked if mode.endswith('_carry') else CAP//HOLDS
            result = plan(replace(source,player=tuple(point)), width=WIDTH, smooth=False,
                          input_buffer=queue,previous_action=queue.requested,switch_delay=delay,
                          first_action=row['top'][index] if i==0 else None,
                          horizon_override=HORIZON,budget=SearchBudget(allowance))
            checked += result.checked_edges
            if result.selected is None:
                reason = 'no_route'
                break
            action = result.selected.actions[0]
        directions,tail = queue.advance(action,HOLD,delay)
        log.append(action)
        turn += float(ANGLES[heading,action])
        heading = action or heading
        for move in directions:
            end = point+root.speed*VECTORS[move]
            safe, clearance = ForwardModel(actual(t)).edges([point],[end],t%2,1)
            if not safe[0]:
                reason = 'contact_or_boundary'
                break
            gap = min(gap,float(clearance[0]))
            point, t = end,t+1
        if reason != 'horizon':
            break
        queue = tail
    if checked>CAP:
        raise AssertionError('Expansion limit exceeded')
    # Only uninterrupted full holds have a calibrated terminal queue.
    score = None
    if t==HORIZON:
        route = Route((),tuple(point),turn=turn,clearance=gap,buffer=queue)
        terminal = SweptCollision(actual(t))
        ttc = _leaf_ttc(terminal,[route],0,delay,expired=lambda:False)[0]
        score = _score(replace(route,ttc=float(ttc)),None,TTC_WEIGHT)[-1]
    return dict(frames=t,score=score,checked=checked,reason=reason,actions=log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    runs = Path('runs')
    votes, discovery, previous, reference = [runs/f'hrl-young-{s}.json' for s in
        ('teacher-votes-002','laser-crossing-002','gate-teacher-001','cross-zero-001')]
    read = lambda p: json.loads(p.read_text())
    excluded = {(r['source'],r['episode']) for r in read(discovery)['cases']+read(previous)['rows']}
    ref = read(reference)
    episodes, rows = {}, []
    for row in read(votes)['rows']:
        source,number = row['source'],row['episode']
        if (source,number) in excluded or row['winner']!=1 or row['teacher']==1:
            continue
        if source not in episodes:
            path = Path(source)
            if digest(path)!=ref['sources'][source]:
                raise ValueError('Capture changed')
            episodes[source] = {ep.number:ep for ep in load_capture(path,ref['worker'],include_legacy_shadows=path in CAPTURES)}
        ep = episodes[source][number]
        if row['frame']+HORIZON>=ep.end:
            raise ValueError('Incomplete replay horizon')
        modes = {}
        for mode in ('once','static','fresh','static_carry','fresh_carry'):
            pairs, choices = [], []
            for delay in (0,1):
                pair = [branch(ep,row,index,delay,mode) for index in (0,1)]
                ranks = [(r['frames'],r['score'] or 0.) for r in pair]
                choices.append(None if ranks[0]==ranks[1] else ranks.index(max(ranks)))
                pairs.append(pair)
            modes[mode] = dict(branches=pairs,votes=choices)
        rows.append(dict(source=source,episode=number,frame=row['frame'],top=row['top'],gain_first=row['gain_first'],
                         archived_votes=row['votes'],modes=modes))
    if len(rows)!=10:
        raise ValueError('Unexpected miss set')
    with out.open('x') as f:
        json.dump(dict(inputs={str(p):digest(p) for p in (votes, discovery,previous,reference)},
                       cap=CAP,per_replan=CAP//HOLDS,rows=rows),f,allow_nan=False,indent=2)


if __name__=='__main__':
    main()
