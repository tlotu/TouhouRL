"""Audit fixed-width teacher votes against archived paired continuations."""
import argparse
from collections import Counter
from dataclasses import astuple, replace
import json
from pathlib import Path

from agent.direction_buffer import DirectionBuffer
from agent.replay_hrl import PADDING
from scripts.audit_budget_capture_ties import CAPTURES
from scripts.audit_budget_extended_ties import MARGIN
from scripts.audit_budget_gate_teacher import evaluate
from scripts.train_replay_hrl import digest, load_capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-earlier', action='store_true')
    args = parser.parse_args()
    out = args.output
    if out.exists():
        parser.error('Output exists')
    runs = Path('runs')
    previous = runs/'hrl-young-gate-teacher-001.json'
    previous_roots = {(r['source'],r['episode'],r['frame']) for r in json.loads(previous.read_text())['rows']}
    archives = [runs/f'hrl-young-{name}-001.json' for name in ('cross-zero','cross-zero-cache','margin-preference')]
    if args.include_earlier:
        archives.extend(runs/f'hrl-young-{name}-001.json' for name in ('capture-ties','late-pairs','stay-up-left'))
    inputs = {str(p):digest(p) for p in [previous,*archives]}
    episodes, seen, rows = {}, set(), []
    skipped = Counter()
    reference = json.loads(archives[0].read_text())
    for archive in archives:
        data = json.loads(archive.read_text())
        if data.get('student',data.get('student_sha256')) != reference['student']:
            raise ValueError('Student changed')
        for label in data['rows']:
            source, number, frame = (label[k] for k in ('source','episode','frame'))
            if (source,number,frame) in previous_roots:
                skipped['previous_root'] += 1
                continue
            trials = label.get('trials')
            if 'stages' in label or 'reason' in label:
                if label['reason'] != 'extended':
                    skipped['no_full_pair'] += 1
                    continue
                trials = label['stages'][str(label['end']-frame)]['values']
            if isinstance(trials, dict):
                trials = [trials[str(a)] for a in label['top']]
            if any(t is None for branch in trials for t in branch):
                skipped['unverified'] += 1
                continue
            path = Path(source)
            if source not in episodes:
                if digest(path) != data.get('sources',data.get('files'))[source]:
                    raise ValueError('Capture changed')
                episodes[source] = {e.number:e for e in load_capture(path,reference['worker'],
                                    cached_shadow=archive==archives[1],include_legacy_shadows=path in CAPTURES)}
            ep = episodes[source][number]
            sample = ep.samples[frame].scene
            if 'queue' in label:
                requested,applied,pending = label['queue']
                queue = DirectionBuffer(requested,applied,tuple(pending))
                position = tuple(label['position'])
            else:
                queue, = ep.priors[frame]
                position = tuple(sample.player)
            top = label['top']
            key = source,number,frame,position,queue,tuple(top)
            if key in seen:
                skipped['duplicate'] += 1
                continue
            seen.add(key)
            scene = replace(sample,player=position,player_radius=sample.player_radius+PADDING)
            searches, votes = [], []
            for delay in (0,1):
                pair = [evaluate(scene,queue,a,delay,72,60) for a in top]
                ranks = [(r['frames'],r['score']) for r in pair]
                votes.append(None if ranks[0]==ranks[1] else ranks.index(max(ranks)))
                searches.append(pair)
            gains = [a['frames']-b['frames'] for a,b in zip(*trials)]
            winner = 0 if min(gains)>=MARGIN else 1 if max(gains)<=-MARGIN else None
            rows.append(dict(archive=str(archive),source=source,episode=number,frame=frame,position=position,
                             queue=astuple(queue),top=top,routes=searches,votes=votes,
                             teacher=votes[0] if votes[0]==votes[1] else None,winner=winner,
                             trials=trials,gain_first=gains))
        print(archive,len(rows),flush=True)
    with out.open('x') as stream:
        json.dump(dict(inputs=inputs,width=72,horizon=60,margin=MARGIN,skipped=skipped,rows=rows),
                  stream,allow_nan=False)


if __name__ == '__main__':
    main()
