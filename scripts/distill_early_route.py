"""Distill imminent failure and a preventive direction from replay continuations."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.label_early_route import BASELINE, ROOT, WINDOW, digest, groups, imminent, read, save


PLAN = ROOT/'frozen.json'
CONFIG = dict(width=24, steps=150, rate=.008, negatives=512, seed=17)
THRESHOLDS = dict(conservative=.8, sensitive=.5)


class PreventiveStudent(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(37,width),nn.Tanh())
        self.risk = nn.Sequential(nn.Linear(width*3,width),nn.Tanh(),nn.Linear(width,1))
        self.action = nn.Sequential(nn.Linear(width*2,width),nn.Tanh(),nn.Linear(width,1))

    def forward(self, x, rank):
        # Rank is zero for directions outside the five eligible candidates.
        z = self.encode(torch.cat((x,rank.unsqueeze(-1)),dim=-1))
        pooled = z.amax(dim=1)
        first = z[torch.arange(len(z)),rank.argmax(dim=1)]
        risk = self.risk(torch.cat((pooled,z.mean(dim=1),first),dim=1))
        scores = self.action(torch.cat((z,pooled[:,None].expand_as(z)),dim=-1)).squeeze(-1)
        return risk.flatten(), scores.masked_fill(rank==0,-1e6)


def ranks(ranking):
    order = np.zeros(9,dtype=np.float32)
    order[ranking] = np.arange(5,5-len(ranking),-1)/5
    return order


def target(v, end):
    # Use the original request when none of the verified changes helps.
    gains = np.zeros(9,dtype=np.float32)
    for t in v['offers']:
        if t['end']>end:
            gains[t['action']] = min((t['end']-end)/48,1.) + 2*(t['outcome']=='trace_end')
    weight = max(float(gains.max()),.25)
    if not gains.any():
        gains[v['original']] = 1.
    return gains/gains.sum(),weight


def dataset():
    files,rows,features,coverage = {},[],[],[]
    for i,key in enumerate(groups()):
        path = ROOT/f'labels-{i}.json'
        data = read(path)
        files[path.name] = digest(path)
        file = ROOT/f'features-{i}.npz'
        if (data['group']!=key or data['features']!=digest(file)
                or data['baseline']!=digest(BASELINE) or data['window']!=WINDOW):
            raise ValueError('Training references differ')
        with np.load(file) as bundle:
            features.append(bundle['x'])
        start = len(rows)
        for p in data['paths']:
            events = []
            for v in p['visits']:
                if (v['index']!=len(rows)-start or v['imminent']!=imminent(v['frame'],p['end'],p['outcome'])
                        or (not v['imminent'] and v['offers'])):
                    raise ValueError('Incorrect target window')
                y,w = target(v,p['end'])
                rows.append((i,ranks(v['ranking']),int(v['imminent']),y,w))
                events.extend(dict(frame=v['frame'],**t) for t in v['offers'])
            best = {n:max([t for t in events if t['rank']<=n],key=lambda t:t['end'],default=None)
                    for n in (2,5)}
            coverage.append(dict(group=key,start=p['start'],delay=p['delay'],end=p['end'],
                                 outcome=p['outcome'],branches=len(events),best=best))
        if len(rows)-start!=len(features[-1]):
            raise ValueError('Unmatched input rows')
    arrays = [np.concatenate(features),*map(np.asarray,zip(*rows))]
    return [torch.from_numpy(a) for a in arrays], files, coverage


def fit(data, omit):
    x,group,rank,hit,y,w = data
    torch.manual_seed(CONFIG['seed'])
    model = PreventiveStudent(CONFIG['width'])
    opt = torch.optim.AdamW(model.parameters(),lr=CONFIG['rate'])
    pos,neg = [torch.where((group!=omit)&(hit==value))[0] for value in (1,0)]
    for _ in range(CONFIG['steps']):
        sample = neg[torch.randint(len(neg),(CONFIG['negatives'],))]
        indices = torch.cat((pos,sample))
        danger,logits = model(x[indices],rank[indices])
        loss = .5*(F.softplus(-danger[:len(pos)]).mean()+F.softplus(danger[len(pos):]).mean())
        direction = -(F.log_softmax(logits[:len(pos)],dim=1)*y[pos]).sum(dim=1)
        loss = loss + (w[pos]*direction).sum()/w[pos].sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.inference_mode()
def predict(model, features, ranking):
    risk,score = model(torch.from_numpy(features[None]),torch.from_numpy(ranks(ranking)[None]))
    return float(risk.sigmoid().item()),int(score.argmax().item())


def load(plan, i):
    name = f'student-{i}.pt'
    if digest(ROOT/name)!=plan['checkpoints'][name]:
        raise ValueError('Changed student')
    model = PreventiveStudent(plan['config']['width'])
    model.load_state_dict(torch.load(ROOT/name,map_location='cpu',weights_only=True))
    return model.eval()


def main():
    torch.set_num_threads(1)
    data,files,coverage = dataset()
    x,group,rank,hit,y,_ = data
    if len(coverage)!=56 or len(x)!=6883-34:
        raise ValueError('Incomplete visits')
    checks,models = [],{}
    print('labels',len(x),int(hit.sum()),sum(r['branches'] for r in coverage),
          [sum(bool(r['best'][n] and r['best'][n]['outcome']=='trace_end') for r in coverage)
           for n in (2,5)],flush=True)
    for i in [*range(len(groups())),-1]:
        model = fit(data,i)
        name = f'student-{i}.pt'
        with (ROOT/name).open('xb') as f:
            torch.save(model.state_dict(),f)
        models[name] = digest(ROOT/name)
        if i<0:
            continue
        mask = group==i
        with torch.inference_mode():
            risk,score = model(x[mask],rank[mask])
        checks.append(dict(group=groups()[i],scores=risk.sigmoid().tolist(),actions=score.argmax(1).tolist()))
        print(i,int((risk.sigmoid()>=.8).sum()),int(hit[mask].sum()),flush=True)
    save(PLAN,dict(config=CONFIG,thresholds=THRESHOLDS,primary='conservative',window=WINDOW,
                   baseline=digest(BASELINE),labels=files,checkpoints=models,checks=checks,coverage=coverage,
                   protocol='One proposal per path before verification. Keep first and propose one of the original '
                            'five. Resume the frozen policy after this hold. No time, delay or endpoint inputs.'))


if __name__=='__main__':
    main()
