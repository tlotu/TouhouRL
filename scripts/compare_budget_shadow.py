"""Separate teacher budget loss from student ordering loss on a new shadow capture."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from agent.replay_hrl import ReplayWorker
from agent.swept_collision import UniqueSweeps
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_replay_budget import MANAGERS, evaluate
from scripts.evaluate_replay_reselection import drive
from scripts.train_budget_ranker import rollout
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, attack_position_summary, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv, restore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    torch.set_num_threads(1)
    parent = json.loads((PREVIOUS/'report.json').read_text())['pooled']
    student = load_student(PREVIOUS,parent['checkpoint'],parent['sha256'],parent['inputs'])
    episodes = load_capture(args.capture,digest(BASE),budget_student=parent['sha256'])
    if not episodes:
        raise ValueError('Empty capture')
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE,device='cpu')
    worker = ReplayWorker(backend.action_logits,prune_failed=True)
    projected = ReplayWorker(lambda obs: np.zeros(9),prune_failed=True,collision_factory=UniqueSweeps)
    policy = PPO.load(MANAGERS['paired'],device='cpu')
    rows, skipped = [], []
    for ep in episodes:
        for start in (0,340):
            if start not in ep.priors:
                skipped.append([ep.number,start])
                continue
            for delay in (0,1):
                anchor = CoverageEnv([ep],worker,verify=True)
                anchor.reset(seed=0,options=dict(episode=0,frame=start,delay=delay))
                env,obs = restore(anchor,duration=None)
                full = drive(env,obs,policy,projected,stop_at_horizon=True,prune_forecast_branches=True)
                full.update(source=ep.source,episode=ep.number,end=env.frame)
                full['attack'] = attack_position_summary([ep],[full])
                case = dict(delay=delay,policy='paired',controller=full)
                short = evaluate(anchor,case,policy,projected,2,2,True,online=True)
                learned = rollout(anchor,delay,student)
                rows.append(dict(episode=ep.number,start=start,delay=delay,full=full,advised=short,student=learned))
    with args.output.open('x') as stream:
        json.dump(dict(capture_sha256=digest(args.capture),student_sha256=parent['sha256'],
                       skipped=skipped,rows=rows),stream,allow_nan=False)


if __name__=='__main__':
    main()
