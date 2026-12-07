"""Summarize measured and uncalibrated fresh decisions in a live student shadow log."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def summarize(capture):
    groups, rows, previous, complete = {}, [], None, False
    with capture.open() as stream:
        for line in stream:
            r = json.loads(line)
            if r['event']=='reset':
                previous = None
            elif r['event']=='summary':
                complete = r['all_requested_completed']
            elif r['event']=='transition':
                obs = r['budget_shadow']
                status = obs['status']
                groups.setdefault(r['episode']+1,Counter())[status] += 1
                timing = r['info']['timing']
                if obs.get('read_to_ready_ms') is not None:
                    rows.append(dict(**obs,read_ms=1000*previous['sample_read_seconds'],
                                     dispatch_ms=1000*timing['input_send_seconds']))
                previous = timing
    if not complete or not rows:
        raise ValueError('Incomplete or untimed capture')
    by_source = {key: timing_stats([r for r in rows if r.get('queue_source') == key])
                 for key in sorted({r['queue_source'] for r in rows if 'queue_source' in r})}
    return dict(episodes=groups,timing=timing_stats(rows),timing_by_queue_source=by_source)


def timing_stats(rows):
    stats = {}
    for k in rows[0]:
        if k.endswith('_ms'):
            values = np.array([r[k] for r in rows])
            p50,p95,p99 = np.percentile(values,[50,95,99]).tolist()
            stats[k] = dict(n=len(values),p50=p50,p95=p95,p99=p99,max=float(max(values)),
                            over_frame=int(sum(values>1000/60)))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = summarize(args.capture)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2)


if __name__=='__main__':
    main()
