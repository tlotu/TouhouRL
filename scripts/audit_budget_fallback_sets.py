"""Label every legal first action at archived training fallback events."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from agent.boundary_control import feasible_actions
from agent.budget_ranker import direction_features
from agent.replay_hrl import HOLD, ReplayWorker
from scripts.correct_budget_ranker import PREVIOUS, load_student, trajectory_states
from scripts.evaluate_replay_budget import small_search
from scripts.train_budget_stop_coverage import BackupRanker
from scripts.train_replay_hrl import BASE, PPO, PPOBackend, digest, load_capture
from scripts.train_replay_mixed_windows import CoverageEnv


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output
    if out.exists():
        parser.error('Output exists')
    runs = Path('runs')
    folder = runs/'hrl-young-stop-backup-protected-001'
    frozen = json.loads((folder/'frozen.json').read_text())
    old = json.loads((folder/'report.json').read_text())
    labels = runs/'hrl-young-stop-rescues-cache-001.json'
    baseline = runs/'hrl-young-escape-gate-cache-001.json'
    data = json.loads(labels.read_text())
    if (digest(labels)!=frozen['labels_sha256'] or digest(baseline)!=data['inputs'][str(baseline)]
            or digest(BASE)!=data['worker'] or digest(folder/'student.pt')!=frozen['checkpoint_sha256']):
        raise ValueError('Archived inputs changed')
    train = {(s['source'],s['episode']) for s in frozen['splits'] if s['split']=='training'}
    groups = defaultdict(dict)
    for event in old['fallback_events']['training']:
        key = tuple(event[k] for k in ('source','episode','start','delay'))
        if key[:2] not in train or event['frame'] in groups[key]:
            raise ValueError('Unexpected event identity')
        groups[key][event['frame']] = event
    torch.set_num_threads(1)
    parent = json.loads((PREVIOUS/'report.json').read_text())['pooled']
    base = load_student(PREVIOUS,parent['checkpoint'],frozen['parent'],parent['inputs'])
    model = BackupRanker(base,parent['inputs'])
    model.adjust.load_state_dict(torch.load(folder/'student.pt',weights_only=True))
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE,device='cpu')
    worker = ReplayWorker(backend.action_logits,prune_failed=True)
    episodes, rows = {}, {}
    for case in json.loads(baseline.read_text())['cases']:
        source,number,start,delay = key = tuple(case[k] for k in ('source','episode','start','delay'))
        if key not in groups:
            continue
        if source not in episodes:
            path = Path(source)
            if digest(path)!=data['sources'][source]:
                raise ValueError('Capture changed')
            episodes[source] = {e.number:e for e in load_capture(path,data['worker'],cached_shadow=True)}
        anchor = CoverageEnv([episodes[source][number]],worker,verify=True)
        anchor.reset(seed=0,options=dict(episode=0,frame=start,delay=0))
        run = case['runs']['baseline']
        for i,(view,obs) in enumerate(trajectory_states(anchor,run)):
            if view.frame not in groups[key]:
                continue
            event = groups[key][view.frame]
            pair = event['shortlist']
            legal = list(feasible_actions(obs,HOLD))
            verified = set()
            small_search(view.scene,view.belief,legal,2,verified=verified)
            x = direction_features(view.scene,obs,view.belief,worker.logits(obs))
            proposal,_ = model.rank_two(torch.from_numpy(x),legal)
            if (run['decisions'][i]['shortlist']!=pair or run['history'][i]['request']!=pair[1]
                    or pair[0] in verified or pair[1] not in verified or proposal[0]!=pair[0]):
                raise AssertionError('Fallback replay differs')
            row = dict(features=x.tolist(),legal=legal,verified=sorted(verified),original=pair,
                       candidate=proposal,origins=[])
            record = rows.setdefault(x.tobytes(),row)
            if any(record[k]!=row[k] for k in ('legal','verified','original','candidate')):
                raise ValueError('Repeated features have conflicting labels')
            record['origins'].append(event)
    values = list(rows.values())
    if (len(values)!=old['training']['fallback_controls'] or
            sum(len(r['origins']) for r in values)!=sum(map(len,groups.values()))):
        raise AssertionError('Incomplete training cohort')
    counts = Counter('retained' if r['original']==r['candidate'] else
                     'safe_change' if r['candidate'][1] in r['verified'] else 'failed_change' for r in values)
    histogram = Counter(len(r['verified']) for r in values)
    with out.open('x') as f:
        json.dump(dict(parent=frozen['parent'],candidate=frozen['checkpoint_sha256'],labels_sha256=digest(labels),
                       counts=counts,verified_counts=histogram,rows=values),f,allow_nan=False)
    print(counts,histogram)


if __name__=='__main__':
    main()
