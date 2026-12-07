"""Compare verified backup replacements under a frozen student continuation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agent.budget_ranker import direction_features
from agent.replay_hrl import ReplayWorker, rebase
from scripts.audit_budget_extended_ties import MARGIN, run_direction
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.train_budget_continuation import student_env
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    runs = Path('runs')
    sets = runs/'hrl-young-fallback-sets-001.json'
    labels = runs/'hrl-young-stop-rescues-cache-001.json'
    data = json.loads(sets.read_text())
    meta = json.loads(labels.read_text())
    if digest(labels)!=data['labels_sha256'] or digest(BASE)!=meta['worker']:
        raise ValueError('Frozen inputs changed')
    baselines = {tuple(r[k] for k in ('source','episode','start','delay')):r for r in meta['runs']}
    parent = json.loads((PREVIOUS/'report.json').read_text())['pooled']
    torch.set_num_threads(1)
    base = load_student(PREVIOUS,parent['checkpoint'],data['parent'],parent['inputs'])
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE,device='cpu')
    worker = ReplayWorker(backend.action_logits,prune_failed=True)
    episodes, rows = {}, []
    for row in data['rows']:
        old,new = row['original'][1],row['candidate'][1]
        if old==new or new not in row['verified']:
            continue
        origin = row['origins'][0]
        source,number,start,delay = key = tuple(origin[k] for k in ('source','episode','start','delay'))
        reference = baselines[key]
        if reference['split']!='training':
            raise AssertionError('Unexpected split')
        if source not in episodes:
            path = Path(source)
            if digest(path)!=meta['sources'][source]:
                raise ValueError('Capture changed')
            episodes[source] = {e.number:e for e in load_capture(path,meta['worker'],cached_shadow=True)}
        ep = episodes[source][number]
        anchor = CoverageEnv([ep],worker,verify=True)
        anchor.reset(seed=0,options=dict(episode=0,frame=start,delay=0))
        env = student_env(anchor,delay,base)
        while env.frame < origin['frame']:
            if env.step(0)[2]:
                raise AssertionError('Premature stop')
        obs = rebase(ep.samples[env.frame].observation,env.position)
        x = direction_features(env.scene,obs,env.belief,worker.logits(obs))
        if (env.frame!=origin['frame'] or env.audit[-1]['shortlist']!=row['original']
                or env.choices[0].route.actions[0]!=old or not np.array_equal(x,row['features'])):
            raise AssertionError('Fallback root changed')
        trials = [[run_direction(env,a,d,ep.end-env.frame) for d in (0,1)] for a in (old,new)]
        if any(t is None for pair in trials for t in pair):
            raise AssertionError('Verified action failed')
        saved = trials[0][delay]
        if (env.frame+saved['frames'],saved['outcome'])!=(reference['end'],reference['outcome']):
            raise AssertionError('Original continuation changed')
        gain = [b['frames']-a['frames'] for a,b in zip(*trials)]
        rows.append(dict(origins=row['origins'],actions=[old,new],verified=row['verified'],trials=trials,
                         gain=gain,preference='new' if min(gain)>=MARGIN else 'old' if max(gain)<=-MARGIN else None))
    if len(rows)!=data['counts']['safe_change']:
        raise AssertionError('Incomplete comparison')
    with out.open('x') as stream:
        json.dump(dict(reference_sha256=digest(sets),student=data['parent'],margin=MARGIN,rows=rows),
                  stream,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
