"""Learn a one-shot wait decision from paired, out-of-fold continuations."""
from collections import Counter

from scripts.distill_early_gate import fit, signed
from scripts.label_preventive_wait import (
    FROZEN, GATE, OUT, PRIMARY, REPORT, digest, gate_paths, groups, read, save, score,
)


MODEL = OUT/'frozen.json'
MAIN = 'first'
MODES = (MAIN,'next')


def fit_head(states,mode):
    examples = []
    for s in states:
        for trial in s['trials']:
            if not signed(trial):
                continue
            if not trial['next']:
                raise ValueError('Non-tie without a next proposal')
            inputs = (s['first'] if mode=='first' else trial['next'])['inputs']
            examples.append(dict(group=s['group'],inputs=inputs,trials=[trial]))
    return fit(examples,'paired')


def decide(head,event):
    return None if not event else score(head,event['inputs'])


def describe(states):
    trials = [t for s in states for t in s['trials']]
    return dict(states=len(states),trials=len(trials),next=sum(t['next'] is not None for t in trials),
                informative_groups=len({s['group'] for s in states if any(signed(t) for t in s['trials'])}),
                signs=Counter(signed(t) for t in trials),completions=Counter(t['delta'] for t in trials),
                conflicts=sum(signed(s['trials'][0])*signed(s['trials'][1])<0 for s in states))


def main():
    files,states,paths = {},[],[]
    for i,key in enumerate(groups()):
        path = OUT/f'labels-{i}.json'
        data = read(path)
        if (data['group']!=key or data['report']!=digest(REPORT)
                or data['source']!=digest(GATE/path.name)):
            raise ValueError('Changed reference')
        files[path.name] = digest(path)
        offset = len(states)
        states.extend(dict(group=key,**s) for s in data['states'])
        for v,old in zip(data['paths'],gate_paths(i),strict=True):
            rejected = bool(old['proposal'] and old['scores'][PRIMARY]<=0)
            row = dict(group=key,start=v['start'],delay=v['delay'],rejected=rejected)
            if v['state'] is not None:
                s = states[offset+v['state']]
                if s['rejected']!=rejected:
                    raise ValueError('First gate differs')
                if rejected:
                    trial = s['trials'][v['delay']]
                    row.update(first=s['first'],next=trial['next'],gain=trial['gain'],delta=trial['delta'])
            paths.append(row)
    if len(paths)!=56 or len(states)!=46 or sum(r['rejected'] for r in paths)!=13:
        raise ValueError('Incomplete training set')
    models = {}
    for key in [*groups(),'pooled']:
        train = [s for s in states if s['group']!=key]
        models[key] = {m:fit_head(train,m) for m in MODES}
    for row in paths:
        if row['rejected']:
            row['scores'] = {m:decide(models[row['group']][m],row[m]) for m in MODES}
    stats = dict(all=describe(states),rejected=describe([s for s in states if s['rejected']]))
    print(stats)
    save(MODEL,dict(report=digest(REPORT),gate=digest(FROZEN),files=files,models=models,paths=paths,
                    primary=MAIN,stats=stats,
                    protocol='Keep first gate fixed. After rejection decide at that proposal whether to try '
                             'the next one once. Compare deciding when the next proposal arrives. '
                             'Use all counterfactual rejections for training only. Equal sign mass, '
                             'episode weighting, double completion changes, omit ties, unit ridge.'))


if __name__=='__main__':
    main()
