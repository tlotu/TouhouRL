"""Diagnose failed backups and the stop following a one-hold replay gain."""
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


@torch.no_grad()
def ranking(model, features, legal):
    x = torch.as_tensor(features,dtype=torch.float32)
    prior = model.base(x)
    delta = model.adjust(x).squeeze(-1)
    first = max(legal,key=lambda a:(float(prior[a]),-a))
    ordered = sorted(set(legal)-{first},key=lambda a:(-float(prior[a]+delta[a]),a))
    return dict(first=first,backup_order=ordered,base=prior.tolist(),delta=delta.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    runs = Path('runs')
    folder = runs/'hrl-young-stop-backup-dual-001'
    read = lambda p: json.loads(p.read_text())
    frozen = read(folder/'frozen.json')
    sets = runs/'hrl-young-fallback-sets-001.json'
    labels = runs/'hrl-young-stop-rescues-cache-001.json'
    meta = read(labels)
    baseline = runs/'hrl-young-escape-gate-cache-001.json'
    if (digest(sets)!=frozen['teacher_sources'][str(sets)] or digest(labels)!=frozen['labels_sha256']
            or digest(baseline)!=meta['inputs'][str(baseline)] or digest(BASE)!=meta['worker']
            or digest(folder/'student.pt')!=frozen['checkpoint_sha256']):
        raise ValueError('Checkpoint or archive changed')
    torch.set_num_threads(1)
    parent = read(PREVIOUS/'report.json')['pooled']
    base = load_student(PREVIOUS,parent['checkpoint'],frozen['parent'],parent['inputs'])
    model = BackupRanker(base,parent['inputs'])
    model.adjust.load_state_dict(torch.load(folder/'student.pt',weights_only=True))
    model.eval()
    failures = []
    for r in read(sets)['rows']:
        scores = ranking(model,r['features'],r['legal'])
        if scores['first']!=r['original'][0]:
            raise AssertionError('First action changed')
        if scores['backup_order'][0] not in r['verified']:
            failures.append(dict(origins=r['origins'],verified=r['verified'],old=r['original'],scores=scores))
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE,device='cpu')
    worker = ReplayWorker(backend.action_logits,prune_failed=True)
    key = lambda c: tuple(c[k] for k in ('source','episode','start','delay'))
    original = {key(c):c['runs']['baseline'] for c in read(baseline)['cases']}
    episodes, cases = {}, []
    for c in read(folder/'report.json')['cases']:
        run = c['candidate']
        source,number,start,delay = key(c)
        old = original[key(c)]
        if run['end']-old['end']!=4:
            continue
        if source not in episodes:
            path = Path(source)
            if digest(path)!=meta['sources'][source]:
                raise ValueError('Capture changed')
            episodes[source] = {e.number:e for e in load_capture(path,meta['worker'],cached_shadow=True)}
        anchor = CoverageEnv([episodes[source][number]],worker,verify=True)
        anchor.reset(seed=0,options=dict(episode=0,frame=start,delay=0))
        env = student_env(anchor,delay,model)
        states = []
        while True:
            if env.frame>=old['end']:
                state = inspect(env)
                obs = rebase(env.episode.samples[env.frame].observation,env.position)
                x = direction_features(env.scene,obs,env.belief,worker.logits(obs))
                state['scores'] = ranking(model,x,state['allowed'])
                states.append(state)
            if env.frame==run['end']:
                break
            if env.step(0)[2]:
                raise AssertionError('Early termination')
        trials = {a:[run_direction(env,a,d,env.episode.end-env.frame) for d in (0,1)]
                  for a in states[-1]['verified']}
        if any(v is None for pair in trials.values() for v in pair):
            raise AssertionError('Verified action rejected')
        _,_,done,_,info = env.step(0)
        if not done or info['outcome']!=run['outcome'] or info['history']!=run['history'] or len(states)!=2:
            raise AssertionError('Replay changed')
        cases.append(dict(source=source,episode=number,start=start,delay=delay,states=states,trials=trials,
                          same_prefix=old['history']==run['history'][:len(old['history'])]))
    if (len(failures),len(cases))!=(3,6):
        raise AssertionError('Unexpected cohort')
    with out.open('x') as stream:
        json.dump(dict(model=frozen['checkpoint_sha256'],report=digest(folder/'report.json'),
                       training_failures=failures,development=cases),stream,indent=2,allow_nan=False)


if __name__=='__main__':
    main()
