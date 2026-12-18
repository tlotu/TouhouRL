"""Verify key branches without trajectory caching and attribute external changes."""
from concurrent.futures import ProcessPoolExecutor

from scripts.audit_robust_turns import OUT, TARGET, check, choose, digest, read, roots, save, step


def replay(task):
    row,seq = task
    _,_,states,cls,_ = roots()
    env = choose(states[row['frame']],cls,row['move'])
    peak = 0
    while True:
        check(env.audit[-1])
        peak = max(peak,env.audit[-1]['checked'])
        env.fixed_delay = seq[env.frame//4]
        reason = step(env)
        if reason:
            break
    if (env.frame,reason,peak,env.padded_contact is not None)!=(
            row['end'],row['outcome'],row['peak'],row['contact']):
        raise ValueError('Uncached outcome changed')
    return row


def main():
    tasks,files = [],{}
    for name,profiles in [('fixed',{'fixed-0','fixed-1'}),('probe',{'persistent-0-0'}),
                          ('test',{'independent-0-0','persistent-0-1'})]:
        path = OUT/f'{name}.json'
        data = read(path)
        files[path.name] = digest(path)
        tasks.extend((r,data['spec']['streams'][r['name']]) for r in data['rows']
                     if r['name'] in profiles and r['move']!=1)
    with ProcessPoolExecutor(7) as pool:
        verified = list(pool.map(replay,tasks))
    path = OUT/'student-001'/'report.json'
    analysis = {}
    for name,rows in read(path)['rows'].items():
        events = [r for r in rows if r['decision']]
        changes = []
        for r in events:
            d = r['decision']
            change = r['student']['end']-r['take']['end']
            if change:
                changes.append(dict(source=r['source'],episode=r['episode'],delay=r['delay'],
                                    frame=d['frame'],before=r['event']['moves'][1],
                                    pick=d['pick'],move=d['move'],gain=change,
                                    fallback=d['move']!=d['pick']))
        analysis[name] = dict(fallbacks=sum(r['decision']['pick']!=r['decision']['move']
                                            for r in events),changes=changes)
    if not any(r['frame']==TARGET and r['move']==0 for r in verified):
        raise ValueError('Missing idle trial')
    save(OUT/'checks.json',dict(files=files,student=digest(path),verified=verified,analysis=analysis))
    print('Verified',len(verified))


if __name__=='__main__':
    main()
