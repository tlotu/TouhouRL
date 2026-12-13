"""Require action-prior support before changing the order of the verified fixed pair."""
import argparse

import torch
from agent.replay_hrl import HOLD

from scripts.audit_sequence_pilot_handoffs import prepare
from scripts.compare_verified_order import GeometryOrder, safer_choice, summarize
from scripts.distill_right_idle_scores import OUT, anchor_at, digest, episodes, fingerprint, load_nets, load_worker, read, save


class SupportedOrder(GeometryOrder):
    decision = None
    lock = False
    threshold = 1.0
    use_ttc = False

    def _rank_scored(self, scores, features, allowed):
        pair, details = super()._rank_scored(scores, features, allowed)
        self.flip = False
        if set(pair) == {0,3} and min(scores[0],scores[3]) > max(scores[[1,2,4,5,6,7,8]]):
            x = torch.from_numpy(features)
            delta = self.model.adjust(torch.cat((x[0],x[3]))).item()
            self.flip = scores[0] != scores[3] and ((scores[3] > scores[0]) !=
                        (scores[3] + delta > scores[0] - delta))
            self.prior = features[:,2]
        return pair,details

    def _select(self, geometry, details):
        original = super()._select(geometry,details)
        if not self.flip or len(geometry) < 2:
            return original
        alternative = safer_choice(dict(reversed(list(geometry.items()))))
        if original == alternative:
            return original
        margin = float(self.prior[alternative]-self.prior[original])
        ttc_gain = float(geometry[alternative][1]-geometry[original][1])
        supported = ttc_gain >= HOLD if self.use_ttc else margin >= self.threshold
        if self.lock:
            if self.decision is None:
                self.decision = supported
            supported = self.decision
        details.update(original=original, alternative=alternative, margin=margin, ttc_gain=ttc_gain, accepted=bool(supported))
        details['proposed'] = alternative if supported else original
        return details['proposed']


class FixedScores(torch.nn.Module):
    """Score the original pair once and expose its trained two-direction adjustment."""
    def __init__(self, model):
        super().__init__()
        self.base, self.adjust = model.base, model.adjust

    def forward(self, x):
        return self.base(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',choices=['held','reuse'])
    parser.add_argument('--geometry',action='store_true')
    args = parser.parse_args()
    name = args.source
    torch.set_num_threads(1)
    archive = OUT/f'{name}.json'
    data = read(archive)
    if data['checkpoint'] != digest(OUT/'student.pt'):
        raise ValueError('Weights differ')
    model = FixedScores(load_nets()['preserved']).eval()
    worker,records = load_worker(),[]
    for ep in episodes(name):
        for c in (v for v in data['paths'] if v['group'] == fingerprint(ep)):
            anchor = anchor_at(ep,worker,c)
            results = {}
            for arm in (('geometry',) if args.geometry else ('local','locked','always')):
                # Configure before the restored anchor's first search.
                cls = type('ConfiguredOrder',(SupportedOrder,),dict(lock=arm=='locked',use_ttc=arm=='geometry',
                           threshold=-float('inf') if arm=='always' else 1.0))
                env = prepare(anchor,model,None,c['delay'],env_class=cls)
                while True:
                    _,_,done,_,info = env.step(0)
                    if done:
                        break
                result = summarize(dict(start=env.start,end=env.frame,outcome=info['outcome'],decisions=env.audit))
                if arm == 'always':
                    # Geometry is inspected in parent order, so its preference counters can differ.
                    if any(result[k]!=c['preserved'][k] for k in ('end','outcome','decisions')):
                        raise ValueError('Unconditional fixed-pair control differs')
                decisions = [{k:d[k] for k in ('frame','original','alternative','margin','ttc_gain','accepted')}
                             for d in env.audit if 'accepted' in d]
                results[arm] = dict(**result,changes=decisions)
            records.append(dict(group=c['group'],episode=ep.number,start=c['start'],delay=c['delay'],
                                parent=c['parent'],preserved=c['preserved'],**results))
        print(name,ep.number,flush=True)
    if len(records) != 12:
        raise ValueError('Incomplete capture')
    prefix = 'ttc' if args.geometry else 'support'
    save(OUT/f'{prefix}-{name}.json',dict(archive=digest(archive),threshold=HOLD if args.geometry else 1.0,paths=records))


if __name__ == '__main__':
    main()
