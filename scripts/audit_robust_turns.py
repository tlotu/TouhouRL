"""Compare single verified interventions under paired delay schedules."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache

import numpy as np

from scripts.audit_blind_search import selected, step
from scripts.collect_wait_changes import clone, key
from scripts.label_early_route import intervene, profiled, small_search, teacher
from scripts.replay_turn_delays import (
    OUT as BASE, anchor_at, cases, check, digest, estimate, fingerprint, gate_paths,
    observe, prepare, read, references, save, setup, stream,
)


OUT = BASE/'robust-001'
REPORT = BASE/'report.json'
TARGET = 324
EARLIEST = 280
FRAMES = tuple(range(TARGET,EARLIEST-1,-4))
SEED = 67133


def schedules(group,end,phase):
    n = (end+3)//4
    if phase=='screen':
        return {f'fixed-{d}':[d]*n for d in (0,1)}
    if phase not in ('probe','test'):
        raise ValueError('Unknown schedule family')
    result = {}
    for name,rate in [('persistent',1/16),('independent',.5)]:
        for i in range(8 if phase=='probe' else 16):
            if phase=='probe' and i==0:
                seq = stream(group,0,end,0,name)
            else:
                rng = np.random.default_rng([SEED,int(phase=='test'),int(name=='persistent'),i])
                seq = [0,*(((rng.random(n-1)<rate).cumsum()%2).tolist())]
            for d in (0,1):
                result[f'{name}-{i}-{d}'] = [x^d for x in seq]
    return result


def task_rows(phase,group,end,choices):
    return [(phase,name,seq,choices) for name,seq in schedules(group,end,phase).items()]


@lru_cache(maxsize=1)
def roots():
    worker,parent,models = setup()
    name = 'fresh'
    for (ep,c,nets,_),gate,ref in zip(cases(name,models),gate_paths(name),references(name),strict=True):
        if ep.number==2 and c['start']==0 and c['delay']==1:
            break
    else:
        raise ValueError('Missing target')
    group = fingerprint(ep)
    record, = [r for r in read(REPORT)['results']['fixed']['events']
               if r['group']==group and r['start']==0 and r['delay']==1]
    event = record['event']
    if (record['source']!=ep.source or not ref['reopened'] or event['retry']['frame']!=TARGET
            or event['moves']!=[5,4] or record['stop']['end']!=1031 or record['take']['end']!=368):
        raise ValueError('Unexpected archived decision')
    env = prepare(anchor_at(ep,worker,c),parent,None,1,env_class=teacher(nets))
    states,info = {},{}
    while True:
        check(env.audit[-1])
        if env.frame in FRAMES:
            ranking = env.full_ranking[:5]
            valid = set()
            small_search(env.scene,env.belief,ranking,2,verified=valid)
            if len(ranking)!=5 or selected(env) not in valid:
                raise ValueError('Invalid original shortlist')
            snapshot = copy(env)
            snapshot.audit = env.audit[-2:]
            snapshot.history = env.history.copy()
            states[env.frame] = snapshot
            info[str(env.frame)] = dict(ranking=ranking,valid=[a for a in ranking if a in valid],
                                         base=selected(env),position=env.position.tolist())
        if env.frame==TARGET:
            break
        if step(env):
            raise ValueError('Lost common prefix')
    prefix = [[h['frame'],h['request']] for h in env.history]
    if (prefix!=gate['actions'][:len(prefix)] or prefix!=ref['actions'][:len(prefix)]
            or observe(env,gate['event'],event['retry'])!=event['obs']
            or estimate(env.history,env.scene.speed)!=event['estimate']):
        raise ValueError('Changed target state')
    return group,ep.end,states,profiled(nets,3,5),info


def choose(root,cls,move):
    branch = clone(root,cls,1)
    if move!=selected(root):
        branch.skipped,branch.coef = root.before
        d = dict(frame=root.frame,shortlist=root.full_ranking[:2])
        branch.audit = [d]
        branch.choices,d['checked'] = intervene(branch,move,d)
    if selected(branch)!=move:
        raise ValueError('Action was not verified')
    check(branch.audit[-1])
    return branch


def follow(env,delays,cache):
    # Cache only exact continuation states within a single absolute delay stream.
    path = []
    while True:
        d = env.audit[-1]
        check(d)
        env.fixed_delay = delays[env.frame//4]
        ident = key(env)
        if ident in cache:
            result = cache[ident]
            break
        frame,cost = env.frame,d['checked']
        reason = step(env)
        path.append((ident,cost,env.padded_contact is not None and env.padded_contact>=frame))
        if reason:
            result = dict(end=env.frame,outcome=reason,peak=0,contact=False)
            break
    for ident,cost,contact in reversed(path):
        result = dict(result,peak=max(cost,result['peak']),contact=contact or result['contact'])
        cache[ident] = result
    return result


def evaluate(task):
    phase,name,seq,choices = task
    _,_,states,cls,info = roots()
    cache,rows = {},[]
    for frame,move in choices:
        if move not in info[str(frame)]['valid']:
            raise ValueError('Unverified move')
        env = choose(states[frame],cls,move)
        result = follow(env,seq,cache)
        rows.append(dict(frame=frame,move=move,name=name,phase=phase,**result))
    return rows


def stats(rows,end):
    if not rows or len({(r['phase'],r['name']) for r in rows})!=len(rows):
        raise ValueError('Missing or duplicated schedules')
    if any(r['peak']>50 or (r['outcome']=='trace_end')!=(r['end']==end) for r in rows):
        raise ValueError('Invalid continuation')
    ends = [r['end'] for r in rows]
    return dict(n=len(rows),complete=ends.count(end),worst=min(ends),mean=sum(ends)/len(ends),
                worst_loss=end-min(ends),contacts=sum(r['contact'] for r in rows))


def summarize(rows,end):
    result = []
    for f,a in sorted({(r['frame'],r['move']) for r in rows},reverse=True):
        batch = [r for r in rows if r['frame']==f and r['move']==a]
        profiles = {r['name'].split('-')[0] for r in batch}
        by_profile = {p:stats([r for r in batch if r['name'].startswith(p+'-')],end)
                      for p in sorted(profiles)}
        result.append(dict(frame=f,move=a,**stats(batch,end),profiles=by_profile))
    return result


def main(jobs):
    OUT.mkdir(exist_ok=True)
    group,end,_,_,info = roots()
    current = [(TARGET,a) for a in info[str(TARGET)]['valid']]
    earlier = [(f,a) for f in FRAMES[1:] for a in info[str(f)]['valid'] if a!=info[str(f)]['base']]
    with ProcessPoolExecutor(jobs) as pool:
        def run(name,phase,choices):
            path = OUT/f'{name}.json'
            tasks = task_rows(phase,group,end,choices)
            spec = dict(reference=digest(REPORT),group=group,phase=phase,seed=SEED,
                        choices=[list(c) for c in choices],streams={t[1]:t[2] for t in tasks})
            if path.exists():
                d = read(path)
                if d['spec']!=spec:
                    raise ValueError('Stale paired experiment')
                return d['rows']
            if phase=='screen':
                tasks = [(p,n,s,c[i::6]) for p,n,s,c in tasks for i in range(6) if c[i::6]]
            rows = [r for batch in pool.map(evaluate,tasks) for r in batch]
            if len(rows)!=len(choices)*len(spec['streams']):
                raise ValueError('Incomplete branch set')
            save(path,dict(spec=spec,rows=rows,summary=summarize(rows,end)))
            print(name,len(rows),flush=True)
            return rows
        fixed = run('fixed','screen',current)
        if {(r['move'],r['name']):r['end'] for r in fixed if r['move'] in (4,5)}!={
                (4,'fixed-0'):1031,(4,'fixed-1'):368,(5,'fixed-0'):368,(5,'fixed-1'):1031}:
            raise ValueError('Lost fixed-delay reversal')
        now = fixed+run('probe','probe',current)
        table = summarize(now,end)
        print(table,flush=True)
        stable = [(r['frame'],r['move']) for r in table if r['complete']==r['n']]
        past,screen = [],[]
        if not stable:
            screen = run('earlier-fixed','screen',earlier)
            viable = [(r['frame'],r['move']) for r in summarize(screen,end) if r['complete']==2]
            if viable:
                past = [r for r in screen if (r['frame'],r['move']) in viable]
                past += run('earlier-probe','probe',viable)
        ranked = sorted(summarize(now+past,end),key=lambda r:(
            r['complete']==r['n'],r['complete'],r['worst'],r['mean'],r['frame']),reverse=True)
        best = [(r['frame'],r['move']) for r in ranked[:3]]
        finalists = list(dict.fromkeys([*current,*best,*[(r['frame'],r['move']) for r in ranked
                                                     if r['complete']==r['n']]]))
        test = run('test','test',finalists)
    report = dict(reference=digest(REPORT),group=group,end=end,info=info,target=table,
                  earlier_fixed=summarize(screen,end),ranked=ranked,finalists=finalists,
                  test=summarize(test,end),protocol='Single change, then frozen next_safe. Fixed delay '
                  'one before the fork. Absolute-time paired streams from the fork. Independent seed '
                  'check on the same episode. Teacher diagnosis only.')
    path = OUT/'report.json'
    if not path.exists():
        save(path,report)
    elif read(path)!=dict(report,finalists=[list(c) for c in finalists]):
        raise ValueError('Changed report')
    print('finalists',finalists,report['test'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=11)
    main(parser.parse_args().jobs)
