"""Report path outcomes, decision latency and repeated same-state comparisons."""
import argparse

import numpy as np

from scripts.profile_sequential_search import CHUNKS, OUT, PLAN, REFERENCE, TRAIN, digest, read, save


def stats(values):
    if not values:
        return dict(n=0)
    p50, p95, p99 = np.percentile(values, [50,95,99]).tolist()
    return dict(n=len(values), mean=sum(values)/len(values), p50=p50, p95=p95, p99=p99,
                peak=max(values), over_frame=sum(v > 1000/60 for v in values))


def cost(samples):
    if not samples:
        return dict(n=0)
    result = stats([s['ms'] for s in samples])
    edges = [s['checked'] for s in samples]
    result.update(mean_edges=sum(edges)/len(edges), peak_edges=max(edges),
                  mean_extra_edges=sum(s['checked']-s['pair_edges'] for s in samples)/len(samples))
    if all('extra_ms' in s for s in samples):
        result['extra'] = stats([s['extra_ms'] for s in samples])
    return result


def limited(row, width):
    # The path matches the full run until a required rank exceeds the cap.
    seq = row['sequential']
    for event in seq['fallback']:
        if len(event['tested']) > width-2:
            return event['frame']-row['start'], False
    return seq['frames'], seq['outcome']=='trace_end'


def outcomes(rows, width):
    base = [limited(r,2) for r in rows]
    trial = [limited(r,width) for r in rows]
    gains = [t[0]-b[0] for b,t in zip(base,trial)]
    return dict(paths=len(rows), complete=sum(t[1] for t in trial), frames=sum(t[0] for t in trial),
                rescued=sum(t[1] and not b[1] for b,t in zip(base,trial)),
                lost=sum(b[1] and not t[1] for b,t in zip(base,trial)),
                longer=sum(g>0 for g in gains), gain=sum(gains))


def report(rows):
    base = [s for r in rows for s in r['base']['samples']]
    seq = [s for r in rows for s in r['sequential']['samples']]
    events = [e for r in rows for e in r['matched']]
    normal = [s for s in seq if 'fallback' not in s]
    extra = [s for s in seq if 'fallback' in s]
    if len(extra) != len(events) or any(limited(r,2) != (r['base']['frames'],r['base']['outcome']=='trace_end')
                                        for r in rows):
        raise ValueError('Unmatched reference')
    paired = {}
    for w in CHUNKS:
        trials = [s for e in events for s in e['trials'][str(w)]]
        paired[w] = cost(trials)
        paired[w]['by_found'] = {str(flag):cost([s for e in events if e['found']==flag
                                                 for s in e['trials'][str(w)]]) for flag in (True,False)}
    return dict(widths={w:outcomes(rows,w) for w in range(2,10)},
                by_delay=[outcomes([r for r in rows if r['delay']==d],9) for d in (0,1)],
                rescued_episodes=len({(r['source'],r['episode']) for r in rows
                                      if limited(r,9)[1] and not limited(r,2)[1]}),
                tested=sum(len(s['fallback']) for s in extra), found=sum(e['found'] for e in events),
                baseline=cost(base), sequential=cost(seq), normal=cost(normal), fallback=cost(extra),
                matched=paired)


def main(tag):
    results = {}
    for split,ref in [('train',TRAIN),('previous',REFERENCE)]:
        path = OUT/f'fallback-{split}-{tag}.json'
        data = read(path)
        if data['plan'] != digest(PLAN) or data['reference'] != digest(ref) or data['split'] != split:
            raise ValueError('Changed evidence')
        rows = data['paths']
        keys = {(r['source'],r['episode'],r['start'],r['delay']) for r in rows}
        if len(keys) != len(rows) or len(rows) != (56 if split=='train' else 12):
            raise ValueError('Missing or duplicate paths')
        results[split] = dict(sha256=digest(path), **report(rows))
        print(split, results[split]['widths'][9], results[split]['fallback'])
    save(OUT/f'fallback-report-{tag}.json', dict(results=results, threshold_ms=1000/60,
         protocol='Offline worker logits through verified selection. No scene acquisition or dispatch. '
                  'Chunk zero is the pair only. Repeated matched timings are separate from path statistics. '
                  'Width caps use the first missing rank on the sequential trajectory.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='001')
    main(parser.parse_args().tag)
