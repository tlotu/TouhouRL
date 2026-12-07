"""Evaluate a locked backup ranker on the separate sequential input capture."""
import argparse
import json
from pathlib import Path

import torch

from agent.replay_hrl import ReplayWorker
from scripts.audit_budget_capture_ties import fingerprint
from scripts.correct_budget_ranker import PREVIOUS, load_student
from scripts.evaluate_budget_third_capture import evaluate_capture
from scripts.train_budget_stop_coverage import BackupRanker
from scripts.train_replay_hrl import BASE, TEST, PPO, PPOBackend, digest, load_capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists')
    read = lambda p: json.loads(p.read_text())
    frozen = read(args.candidate/'frozen.json')
    labels = Path('runs/hrl-young-stop-rescues-cache-001.json')
    data = read(labels)
    if (digest(labels)!=frozen['labels_sha256'] or digest(BASE)!=data['worker']
            or digest(args.candidate/'student.pt')!=frozen['checkpoint_sha256']):
        raise ValueError('Frozen inputs changed')
    torch.set_num_threads(1)
    parent = read(PREVIOUS/'report.json')['pooled']
    base = load_student(PREVIOUS,parent['checkpoint'],frozen['parent'],parent['inputs'])
    candidate = BackupRanker(base,parent['inputs'])
    candidate.adjust.load_state_dict(torch.load(args.candidate/'student.pt',weights_only=True))
    candidate.eval()
    prior_dir = Path('runs/hrl-young-stop-backup-two-layer-001')
    prior = read(prior_dir/'frozen.json')
    if prior['parent']!=frozen['parent'] or digest(prior_dir/'student.pt')!=prior['checkpoint_sha256']:
        raise ValueError('Previous candidate changed')
    previous = BackupRanker(base,parent['inputs'])
    previous.adjust.load_state_dict(torch.load(prior_dir/'student.pt',weights_only=True))
    previous.eval()
    known = set()
    for source,checksum in data['sources'].items():
        path = Path(source)
        if digest(path)!=checksum:
            raise ValueError('Source changed')
        known.update(fingerprint(ep) for ep in load_capture(path,data['worker'],cached_shadow=True))
    ids = [fingerprint(ep) for ep in load_capture(TEST,data['worker'])]
    if len(set(ids))!=len(ids) or known.intersection(ids):
        raise ValueError('Repeated episode')
    backend = PPOBackend.__new__(PPOBackend)
    backend.model = PPO.load(BASE,device='cpu')
    worker = ReplayWorker(backend.action_logits,prune_failed=True)
    checksum,cases,skipped = evaluate_capture(dict(starts=[0,340],delays=[0,1]),
        {**data['sources'],str(BASE):data['worker']},worker,dict(base=base,previous=previous,expanded=candidate))
    with args.output.open('x') as stream:
        json.dump(dict(candidate=frozen['checkpoint_sha256'],previous=prior['checkpoint_sha256'],
                       source=str(TEST),sha256=checksum,episode_hashes=ids,cases=cases,skipped=skipped),
                  stream,allow_nan=False)


if __name__=='__main__':
    main()
