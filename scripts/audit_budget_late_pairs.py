"""Audit uncovered top-two pairs at calibrated late-game training states."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from agent.boundary_control import feasible_actions
from agent.budget_ranker import direction_features
from agent.replay_hrl import HOLD, ReplayWorker, rebase
from scripts.audit_budget_capture_ties import CAPTURES, label, weight_endpoint_groups, fingerprint
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.train_budget_continuation import student_env
from scripts.train_replay_hrl import BASE, TRAIN, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


FIRST = Path('runs/hrl-young-extended-ties-001.json')
SECOND = Path('runs/hrl-young-capture-ties-001.json')


def prior_coverage(first, second):
    known, used = set(), set()
    for row in first['records']:
        used.add((row['source'],row['episode'],row['frame']))
        known.update(tuple(sorted(p['actions'])) for p in row['pairs'] if p['robust_winner'] is not None)
    for row in second['rows']:
        used.add((row['source'],row['episode'],row['frame']))
        if 'endpoint_group' in row:
            known.add(tuple(sorted(row['top'])))
    return known, used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    first, second = [json.loads(p.read_text()) for p in (FIRST,SECOND)]
    known, used = prior_coverage(first,second)
    parent = json.loads((PREVIOUS/'report.json').read_text())['pooled']
    model = load_student(PREVIOUS,parent['checkpoint'],parent['sha256'],parent['inputs'])
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE, device='cpu')
    worker = ReplayWorker(backend.action_logits, prune_failed=True)
    model_hash = digest(BASE)
    if not (first['model_sha256']==second['student_sha256']==parent['sha256']
            and model_hash==second['base_sha256']==first['sources'][str(BASE)]):
        raise ValueError('Frozen inputs differ')
    rows, scans, files, identities = [], [], {}, set()
    for path in [*TRAIN,*CAPTURES]:
        files[str(path)] = digest(path)
        if files[str(path)] != {**first['sources'],**second['files']}[str(path)]:
            raise ValueError('Capture changed')
        episodes = load_capture(path, model_hash, include_legacy_shadows=path in CAPTURES)
        for i,ep in enumerate(episodes):
            identity = fingerprint(ep)
            if identity in identities:
                raise ValueError('Duplicate trajectory')
            identities.add(identity)
            counts, pairs, picks = Counter(), Counter(), {}
            for frame in range(((ep.end+7)//8)*4, ep.end-91, HOLD):
                counts['scheduled'] += 1
                if len(ep.priors.get(frame, ())) != 1:
                    counts['uncalibrated'] += 1
                    continue
                if (ep.source,ep.number,frame) in used:
                    counts['already_examined'] += 1
                    continue
                sample = ep.samples[frame]
                obs = rebase(sample.observation, np.asarray(sample.scene.player))
                allowed = feasible_actions(obs,HOLD)
                x = direction_features(sample.scene,obs,ep.priors[frame],worker.logits(obs))
                with torch.inference_mode():
                    scores = model(torch.from_numpy(x)).numpy()
                top = sorted(allowed,key=lambda a:(-scores[a],a))[:2]
                pair = tuple(sorted(top))
                if len(pair)!=2:
                    counts['singleton'] += 1
                    continue
                pairs[pair] += 1
                if pair in known:
                    continue
                # One representative per pair per episode quarter, at its midpoint if available.
                quarter = 2 if 4*frame < 3*ep.end else 3
                distance = abs(8*frame-(2*quarter+1)*ep.end)
                k = (pair,quarter)
                if k not in picks or (distance,frame) < picks[k][:2]:
                    picks[k] = distance,frame,top
            scans.append(dict(source=ep.source,episode=ep.number,end=ep.end,identity=identity,counts=counts,
                              pairs=[dict(pair=p,n=n) for p,n in sorted(pairs.items())],picks=len(picks)))
            for _,frame,top in sorted(picks.values(), key=lambda p:p[1]):
                anchor = CoverageEnv(episodes,worker,verify=True)
                anchor.reset(seed=0,options=dict(episode=i,frame=frame,delay=0))
                row = label(student_env(anchor,0,model))
                if row['top']!=top:
                    raise AssertionError('Prescreen shortlist drift')
                rows.append(row)
            print(path.name,ep.number,counts['scheduled'],len(picks),Counter(r['reason'] for r in rows),flush=True)
    weight_endpoint_groups(rows)
    with out.open('x') as f:
        json.dump(dict(sources=files, student_sha256=parent['sha256'], base_sha256=model_hash,
                       prior_reports={str(p):digest(p) for p in (FIRST,SECOND)}, known=sorted(known),
                       scans=scans, rows=rows),f,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
