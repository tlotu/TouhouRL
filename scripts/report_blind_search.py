"""Verify early alternatives and summarize coverage versus whole-path rescues."""
import argparse

import torch

from scripts.audit_blind_search import (
    CONFIG, OUT, RESULT, SLOTS, anchor_at, digest, inputs, policy, prepare, read, run,
    save, small_search, start, step,
)
from scripts.audit_blind_early import WINDOW, fork


def finished(row):
    return row['outcome']=='trace_end'


def alternatives(row,limit,width):
    return [dict(frame=d['frame'],lead=d['lead'],**t) for d in row['probes']
            if 0<d['lead']<=limit for t in d['offers'] if t['rank']<=width]


def best(row,limit,width):
    return max(alternatives(row,limit,width),
               key=lambda t:(finished(t),t['end'],-t['lead'],-t['rank']),default=None)


def sequential(models):
    class Sequential(policy(models,2,2)):
        def _search_pair(self,top,details):
            choices,cost = super()._search_pair(top,details)
            if not choices:
                details['fallback'] = []
                for a in self.full_ranking[2:]:
                    details['fallback'].append(a)
                    choices,n = small_search(self.scene,self.belief,[a],2,
                                             select_verified=lambda g:self._select(g,details))
                    cost += n
                    if choices:
                        break
            return choices,cost
    return Sequential


def verify(slot):
    ep,cases,worker,parent,models = inputs(slot)
    early = read(OUT/f'search-early-{slot}.json')
    rows = []
    for case in cases:
        env = prepare(anchor_at(ep,worker,case),parent,None,case['delay'],env_class=sequential(models))
        seq = run(env)
        actions = case['next_safe']['actions']
        if seq['actions'][:len(actions)]!=actions or seq['peak']>90:
            raise ValueError('Invalid sequential fallback')
        checked = []
        if not finished(case['next_safe']):
            row, = [r for r in early['paths'] if r['delay']==case['delay']]
            for width in (2,4,9):
                alt = best(row,WINDOW,width)
                if not alt or not finished(alt) or alt in checked:
                    continue
                root = start(ep,case,worker,parent,models,'base')
                while root.frame<alt['frame']:
                    if step(root):
                        raise ValueError('Alternative not reached')
                if root.full_ranking[alt['rank']-1]!=alt['action'] or root.frame!=alt['frame']:
                    raise ValueError('Wrong candidate')
                branch = fork(root,alt['action'])
                result = run(branch)
                if not finished(result) or result['end']!=alt['end'] or result['peak']>20:
                    raise ValueError('Uncached rescue differs')
                checked.append(alt)
        rows.append(dict(delay=case['delay'],sequential=seq,checked=checked))
    save(OUT/f'search-verified-{slot}.json',dict(reference=digest(RESULT),paths=rows))


def load(prefix,slot):
    data = read(OUT/f'search-{prefix}-{slot}.json')
    if data['reference']!=digest(RESULT):
        raise ValueError('Mixed references')
    return {r['delay']:r for r in data['paths']}


def aggregate():
    rows = []
    for slot in range(len(SLOTS)):
        main,depth,early,checks = [load(s,slot) for s in ('width-depth-v2','depth-check-v2','early','verified')]
        old = load('width-depth',slot)
        old_depth = load('depth-check',slot)
        for delay,row in main.items():
            test = depth[delay]
            row.update(soft3=test['soft3'],soft4=test['soft4'],sequential=checks[delay]['sequential'])
            for k in (*CONFIG,'soft3','soft4'):
                source = (old_depth if k.startswith('soft') else old)[delay][k]
                if any(source[f]!=v for f,v in row[k].items() if f not in ('edges','peak')):
                    raise ValueError('Corrected accounting changed a trajectory')
            if not finished(row['base']):
                pair = early[delay]
                row['probe'] = test['probe']
                stop = row['stop']
                if row['probe']['robust']!=stop['eight_frames'] or pair['end']!=stop['frame']:
                    raise ValueError('Failure probe differs')
                row['at_stop'] = pair['probes'][-1]['offers']
                if [t['action'] for t in row['at_stop']]!=stop['eight_frames']:
                    raise ValueError('Incomplete stop alternatives')
                row['early'] = {}
                for width in (2,4,9):
                    t = best(pair,WINDOW,width)
                    if t and finished(t) and t not in checks[delay]['checked']:
                        raise ValueError('Unconfirmed rescue')
                    row['early'][width] = t
                row['latest_wins'] = {n:[any(finished(t) for t in alternatives(pair,n,w)) for w in (2,4,9)]
                                      for n in (4,8,16,24,32,64)}
                row['trials'] = len(alternatives(pair,WINDOW,9))
                if not row['early'][9] or not finished(row['early'][9]):
                    more = load('extended',slot)[delay]
                    row['extended'] = best(more,2*WINDOW,9)
                    row['extra_trials'] = len(alternatives(more,2*WINDOW,9))
            rows.append(row)
    if len(rows)!=12 or {(r['episode'],r['start'],r['delay']) for r in rows}!=set(
            (e,s,d) for e,s in SLOTS for d in (0,1)):
        raise ValueError('Incomplete evaluation')
    return rows


def report():
    rows = aggregate()
    failed = [r for r in rows if not finished(r['base'])]
    stats = {}
    for k in (*CONFIG,'soft3','soft4','sequential'):
        n = sum(r[k]['decisions'] for r in rows)
        stats[k] = dict(complete=sum(finished(r[k]) for r in rows),
                        rescued=sum(finished(r[k]) for r in failed),
                        lost=sum(finished(r['base']) and not finished(r[k]) for r in rows),
                        frames=sum(r[k]['frames'] for r in rows),
                        avg_edges=sum(r[k]['edges'] for r in rows)/n,
                        peak=max(r[k]['peak'] for r in rows),decisions=n,
                        fallbacks=sum(len(r[k]['fallback']) for r in rows))
    wins = {n:[sum(r['latest_wins'][n][i] for r in failed) for i in range(3)] for n in (4,8,16,24,32,64)}
    print(stats,wins)
    save(OUT/'search-summary.json',dict(reference=digest(RESULT),policies=stats,early_wins= wins,
         early_widths=[2,4,9],early_trials=sum(r['trials'] for r in failed),
         extra_trials=sum(r.get('extra_trials',0) for r in failed),
         note='Early wins are hindsight maxima over one change, excluding the failed decision. '
              'Extended trials cover unresolved paths only. Relaxed probes never steer the replay.',paths=rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['report',*map(str,range(len(SLOTS)))])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage=='report':
        report()
    else:
        verify(int(args.stage))
