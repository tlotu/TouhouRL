"""Compare fixed-first offline beams at the two changed paired replay states."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from agent.direction_buffer import DirectionBuffer
from agent.forward_model import ForwardModel
from agent.replay_hrl import HOLD, PADDING
from agent.short_planner import LONG_HORIZON, SHORT_HORIZON, TTC_WEIGHT, VECTORS, _score, plan
from scripts.train_replay_hrl import digest, load_capture


def evaluate(scene, queue, action, delay, width, horizon):
    result = plan(scene, previous_action=queue.requested, width=width, smooth=False,
                  horizon_override=horizon, input_buffer=queue, switch_delay=delay, first_action=action)
    route = result.selected
    if route is None or route.actions[0] != action or not result.ttc_evaluated:
        raise AssertionError('Expected a scored route with the requested first action')
    reference = ForwardModel(scene)
    position = np.asarray(scene.player)
    frame = 0
    for move in route.actions:
        directions, queue = queue.advance(move, HOLD, delay)
        for direction in directions:
            end = position + scene.speed * VECTORS[direction]
            if not reference.edges([position], [end], frame, 1)[0][0]:
                raise AssertionError('Independent motion check failed')
            position, frame = end, frame + 1
    np.testing.assert_allclose(position, route.point, atol=1e-6)
    return dict(action=action, frames=frame, score=_score(route, None, TTC_WEIGHT)[-1],
                clearance=route.clearance, ttc=route.ttc, turn=route.turn, actions=route.actions,
                stop=result.stop_reason, checked=result.checked_edges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    labels = Path('runs/hrl-young-cross-zero-cache-001.json')
    paired = Path('runs/hrl-young-escape-gate-cache-001.json')
    archive = json.loads(labels.read_text())
    closed = json.loads(paired.read_text())
    if any(archive[k] != closed[k] for k in ('worker','student','sources')):
        raise ValueError('Mismatched references')
    changed = {(c['source'],c['episode'],r['frame']) for c in closed['cases']
               for r in c['runs']['gate']['decisions'] if r['before'] != r['chosen']}
    rows = []
    for label in archive['rows']:
        key = label['source'],label['episode'],label['frame']
        if key not in changed:
            continue
        path = Path(key[0])
        if digest(path) != archive['sources'][str(path)]:
            raise ValueError('Capture changed')
        episode, = [ep for ep in load_capture(path, archive['worker'], cached_shadow=True) if ep.number == key[1]]
        sample = episode.samples[key[2]].scene
        scene = replace(sample, player=tuple(label['position']), player_radius=sample.player_radius+PADDING)
        requested, applied, pending = label['queue']
        queue = DirectionBuffer(requested,applied,tuple(pending))
        for width,horizon in ((36,SHORT_HORIZON),(36,LONG_HORIZON),(72,LONG_HORIZON)):
            for delay in (0,1):
                routes = [evaluate(scene,queue,a,delay,width,horizon) for a in label['top']]
                ranks = [(r['frames'],r['score']) for r in routes]
                winner = None if ranks[0] == ranks[1] else label['top'][ranks.index(max(ranks))]
                rows.append(dict(source=key[0],episode=key[1],frame=key[2],top=label['top'],position=label['position'],
                                 queue=label['queue'],width=width,horizon=horizon,delay=delay,routes=routes,
                                 teacher=winner,continuations=[t[delay] for t in label['trials']]))
    if len(changed) != 2 or len(rows) != 12:
        raise AssertionError('Incomplete decision comparison')
    with out.open('x') as stream:
        json.dump(dict(inputs={str(p):digest(p) for p in (labels,paired)},rows=rows),stream,allow_nan=False,indent=2)


if __name__ == '__main__':
    main()
