"""Label the next training stop after a learned backup rescues the baseline."""
import argparse
import json
from pathlib import Path

import torch

from agent.budget_ranker import direction_features
from agent.replay_hrl import ReplayWorker, rebase
from scripts.audit_budget_extended_ties import run_direction
from scripts.audit_budget_stop_options import inspect
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.train_budget_continuation import student_env
from scripts.train_budget_stop_coverage import BackupRanker
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


def state_key(source, number, state):
    return source, number, state['frame'], json.dumps([state[k] for k in ('position','queue','belief')])


def shifted_runs(data, episodes, skipped):
    for split in data['splits']:
        if split['split'] != 'training':
            continue
        source, number = split['source'], split['episode']
        ep = episodes[source][number]
        for start in range(96,ep.end,192):
            if start not in ep.priors:
                skipped.append(dict(source=source,episode=number,start=start))
                continue
            for delay in (0,1):
                yield dict(**split,start=start,delay=delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--shifted-starts', action='store_true')
    args = parser.parse_args()
    out = args.output
    if out.exists():
        parser.error('Output exists')
    runs = Path('runs')
    labels = runs/'hrl-young-stop-rescues-cache-001.json'
    folder = runs/'hrl-young-stop-backup-dual-001'
    data = json.loads(labels.read_text())
    frozen = json.loads((folder/'frozen.json').read_text())
    if (digest(labels)!=frozen['labels_sha256'] or digest(BASE)!=data['worker']
            or digest(folder/'student.pt')!=frozen['checkpoint_sha256']):
        raise ValueError('Inputs changed')
    torch.set_num_threads(1)
    parent = json.loads((PREVIOUS/'report.json').read_text())['pooled']
    base = load_student(PREVIOUS,parent['checkpoint'],frozen['parent'],parent['inputs'])
    model = BackupRanker(base,parent['inputs'])
    model.adjust.load_state_dict(torch.load(folder/'student.pt',weights_only=True))
    model.eval()
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE,device='cpu')
    worker = ReplayWorker(backend.action_logits,prune_failed=True)
    episodes, cases, states, skipped = {}, [], {}, []
    for source,checksum in data['sources'].items():
        path = Path(source)
        if digest(path)!=checksum:
            raise ValueError('Capture changed')
        episodes[source] = {e.number:e for e in load_capture(path,data['worker'],cached_shadow=True)}
    rows = data['runs']
    previous_hash = None
    if args.shifted_starts:
        previous = runs/'hrl-young-second-stops-001.json'
        prior = json.loads(previous.read_text())
        if prior['parent']!=frozen['checkpoint_sha256'] or prior['labels_sha256']!=digest(labels):
            raise ValueError('Incompatible original next stops')
        previous_hash = digest(previous)
        for record in prior['states']:
            states[state_key(record['source'],record['episode'],record['state'])] = record
        rows = shifted_runs(data,episodes,skipped)
    for row in rows:
        if row['split']!='training':
            continue
        reference = None
        if not args.shifted_starts:
            if 'stop_index' not in row:
                continue
            reference = data['stops'][row['stop_index']]['state']
            if not reference['verified']:
                continue
        source,number,start,delay = (row[k] for k in ('source','episode','start','delay'))
        ep = episodes[source][number]
        anchor = CoverageEnv([ep],worker,verify=True)
        anchor.reset(seed=0,options=dict(episode=0,frame=start,delay=0))
        env = student_env(anchor,delay,base)
        case = dict(source=source,episode=number,start=start,delay=delay)
        if reference is None:
            while True:
                _,_,done,_,info = env.step(0)
                if done:
                    break
            case.update(root=env.frame,baseline_outcome=info['outcome'])
            if info['outcome']!='no_verified_route':
                cases.append(case)
                continue
        else:
            while env.frame<row['end']:
                if env.step(0)[2]:
                    raise AssertionError('Premature baseline stop')
            if json.loads(json.dumps(inspect(env)))!=reference:
                raise AssertionError('Baseline root changed')
        env.model = model
        env._prepare()
        action = env.choices[0].route.actions[0] if env.choices else None
        case.update(root=env.frame,action=action)
        cases.append(case)
        if action is None:
            continue
        while True:
            _,_,done,_,info = env.step(0)
            if done:
                break
        case.update(end=env.frame,outcome=info['outcome'])
        if info['outcome']!='no_verified_route':
            continue
        state = inspect(env)
        key = state_key(source,number,state)
        if key not in states:
            obs = rebase(ep.samples[env.frame].observation,env.position)
            x = direction_features(env.scene,obs,env.belief,worker.logits(obs))
            trials = {a:[run_direction(env,a,d,ep.end-env.frame) for d in (0,1)] for a in state['verified']}
            if any(t is None for pair in trials.values() for t in pair):
                raise AssertionError('Verified branch failed')
            states[key] = dict(source=source,episode=number,state=state,features=x.tolist(),trials=trials,
                               index=len(states))
        case['next_index'] = states[key]['index']
    with out.open('x') as f:
        json.dump(dict(parent=frozen['checkpoint_sha256'],labels_sha256=digest(labels),cases=cases,
                       states=list(states.values()),previous_sha256=previous_hash,skipped=skipped),f,allow_nan=False)


if __name__=='__main__':
    main()
