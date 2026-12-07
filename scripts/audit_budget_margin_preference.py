"""Prospective comparison when the escape margin separates the student's top two."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from agent.boundary_control import feasible_actions
from agent.budget_ranker import direction_features
from agent.replay_hrl import ReplayWorker, HOLD, rebase
from scripts.audit_budget_escape_margin import EXAMPLES, LABELS, margins, warning
from scripts.audit_budget_extended_ties import run_direction
from scripts.audit_budget_capture_ties import CAPTURES
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.train_budget_continuation import student_env
from scripts.train_replay_hrl import BASE, TRAIN, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    exclude={(z['source'],z['episode']) for z in json.loads(EXAMPLES.read_text())['cases']}
    used={(z['source'],z['episode'],z['frame']) for p in LABELS for z in json.loads(p.read_text())['rows']}
    sources=json.loads(LABELS[1].read_text())['sources']
    parent=json.loads((PREVIOUS/'report.json').read_text())['pooled']
    student=load_student(PREVIOUS,parent['checkpoint'],parent['sha256'],parent['inputs'])
    backend=PPOBackend.__new__(PPOBackend)
    backend.model=PPO.load(BASE,device='cpu')
    worker=ReplayWorker(backend.action_logits,prune_failed=True)
    counts=Counter()
    rows=[]
    for path in [*TRAIN,*CAPTURES]:
        if digest(path)!=sources[str(path)]:
            raise ValueError('Training capture changed')
        episodes=load_capture(path,digest(BASE),include_legacy_shadows=path in CAPTURES)
        for i,ep in enumerate(episodes):
            if (ep.source,ep.number) in exclude:
                continue
            picks={}
            for f in range(0,ep.end-91,12):
                if (ep.source,ep.number,f) in used or len(ep.priors.get(f,()))!=1:
                    continue
                sample=ep.samples[f]
                on,wave=warning(sample.scene)
                if on is None:
                    continue
                obs=rebase(sample.observation,np.asarray(sample.scene.player))
                allowed=feasible_actions(obs,HOLD)
                x=direction_features(sample.scene,obs,ep.priors[f],worker.logits(obs))
                with torch.inference_mode():
                    scores=student(torch.from_numpy(x)).numpy()
                top=sorted(allowed,key=lambda a:(-scores[a],a))[:2]
                if len(top)!=2:
                    continue
                counts['eligible']+=1
                queue,=ep.priors[f]
                slack=margins(sample.scene,queue,on,wave,True,top)
                if slack[0]==slack[1]:
                    continue
                counts['different']+=1
                # Balance preference for the original first/second move within each half episode.
                key=(f*2>=ep.end,slack[1]>slack[0])
                target=ep.end*(.75 if key[0] else .25)
                priority=(abs(f-target),f)
                if key not in picks or priority<picks[key][0]:
                    picks[key]=(priority,top,slack,on)
            for (_,f),top,slack,on in picks.values():
                anchor=CoverageEnv(episodes,worker,verify=True)
                anchor.reset(seed=0,options=dict(episode=i,frame=f,delay=0))
                root=student_env(anchor,0,student)
                if root.audit[-1]['shortlist']!=top:
                    raise AssertionError('Shortlist changed')
                trials=[[run_direction(root,a,d,ep.end-f) for d in (0,1)] for a in top]
                rows.append(dict(source=ep.source,episode=ep.number,frame=f,top=top,margin=slack,on=on,trials=trials))
            print(ep.source,ep.number,len(picks),flush=True)
    with out.open('x') as stream:
        json.dump(dict(counts=counts,sources=sources,student_sha256=parent['sha256'],rows=rows),
                  stream,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
