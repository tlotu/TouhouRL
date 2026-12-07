"""Audit shadow calibration coverage and the first paired replay divergence."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from agent.forward_model import scene_from_observation
from agent.replay_hrl import SCALE
from scripts.analyze_input_switch import classify_switch
from scripts.live_budget_shadow import ShadowInputTracker
from scripts.train_replay_hrl import digest


def coverage(capture):
    episodes = {}
    complete = False
    with capture.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['event'] == 'summary':
                complete = row['all_requested_completed']
            if row['event'] == 'reset':
                tracker = ShadowInputTracker()
                stats = dict(fresh=Counter(), events=[])
                episodes[row['episode'] + 1] = stats
            if row['event'] != 'transition':
                continue
            if not row['commitment_active']:
                stats['fresh'][tracker.source] += 1
                if row['budget_shadow']['status'] == 'measured':
                    stats['fresh']['logged_measured'] += 1
            scene = scene_from_observation(row['observation'])[0]
            event = tracker.observe(scene, row)
            if event:
                info = row['info']
                timing = info['timing']
                frames = info['delta_frames']
                detail = dict(event=event, start=info['elapsed_frames'] - frames,
                              end=info['elapsed_frames'], previous=timing['previous_action'],
                              requested=row['action'])
                if event == 'lost':
                    end = (np.asarray(row['next_observation']['player'][:2]) + 1.) * SCALE
                    kind, sequences = classify_switch(scene.player, end, frames,
                                                      timing['previous_action'], row['action'])
                    detail.update(displacement=(end - scene.player).tolist(), compatible=kind,
                                  moves=sequences, dispatch=timing.get('input_dispatch'),
                                  age_ms=1000 * timing['observation_age_seconds'],
                                  send_ms=1000 * timing['input_send_seconds'])
                stats['events'].append(detail)
    if not complete:
        raise ValueError('Incomplete capture')
    return episodes


def first_divergence(case):
    student = case['student']
    decisions = {d['frame']: d for d in student['decisions']}
    advised = {d['frame']: d for d in case['advised']['decisions']}
    history = student['history']
    result = {k: case[k] for k in ('episode', 'start', 'delay')}
    for i, teacher_step in enumerate(case['full']['history']):
        frame, teacher = teacher_step['frame'], teacher_step['request']
        small = advised[frame]
        if small['chosen'] != teacher or small['teacher'] != teacher:
            raise ValueError('Advised search did not reproduce the teacher')
        step = history[i] if i < len(history) else None
        if step and (step['frame'] != frame or step['start'] != teacher_step['start']):
            raise ValueError('Mismatch before common decision')
        if step and step['request'] == teacher:
            continue
        shortlist = decisions[frame]['shortlist']
        rank = shortlist.index(teacher) + 1 if teacher in shortlist else None
        kind = ('missing_from_two' if rank is None else
                'ranked_second' if rank == 2 and step and step['request'] == shortlist[0]
                else 'verification')
        return dict(**result, frame=frame, prefix_decisions=i, teacher=teacher,
                    shortlist=shortlist, chosen=step['request'] if step else None,
                    teacher_rank=rank, kind=kind)
    return dict(**result, kind='matched')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('comparison', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    comparison = json.loads(args.comparison.read_text())
    if comparison['capture_sha256'] != digest(args.capture):
        parser.error('Comparison and capture differ')
    report = dict(capture_sha256=comparison['capture_sha256'], comparison_sha256=digest(args.comparison),
                  episodes=coverage(args.capture),
                  first_divergences=[first_divergence(c) for c in comparison['rows']])
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
