"""Reproduce hindsight completions without continuation caching."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from scripts.evaluate_early_route import (
    GROUPS, PLAN, ROOT, anchor_at, cases, check, complete, digest, fingerprint, groups,
    intervene, prepare, profiled, read, run, save, setup,
)


def scheduled(models, trial):
    class Scheduled(profiled(models,3,5)):
        def _search_pair(self,top,details):
            if self.frame==trial['frame']:
                if self.full_ranking[trial['rank']-1]!=trial['action']:
                    raise ValueError('Changed ranking')
                return intervene(self,trial['action'],details)
            return super()._search_pair(top,details)
    return Scheduled


def verify(index):
    plan = read(PLAN)
    path = ROOT/f'verified-{index}.json'
    if path.exists():
        if read(path)['plan']!=digest(PLAN):
            raise ValueError('Stale verification')
        return
    expected = {(p['start'],p['delay']):p['best']['5'] for p in plan['coverage']
                if p['group']==groups()[index] and p['best']['5'] and complete(p['best']['5'])}
    results = []
    if expected:
        worker,parent,models = setup()
        for ep,c,nets,ref in cases(index,models):
            t = expected.pop((c['start'],c['delay']),None)
            if not t:
                continue
            cls = scheduled(nets,t)
            env = prepare(anchor_at(ep,worker,c),parent,None,c['delay'],env_class=cls)
            result = run(env)
            pos = (t['frame']-c['start'])//4
            if (not complete(result) or result['end']!=t['end'] or result['actions'][:pos]!=ref['actions'][:pos]
                    or result['actions'][pos]!=[t['frame'],t['action']]
                    or ref['actions'][pos][1]==t['action']):
                raise ValueError('Unconfirmed completion')
            for d in env.audit:
                check(d)
            results.append(dict(group=fingerprint(ep),start=c['start'],delay=c['delay'],trial=t,**result))
    if expected:
        raise ValueError('Missing cases')
    save(path,dict(plan=digest(PLAN),results=results))
    print(index,len(results),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=int,default=4)
    with ProcessPoolExecutor(parser.parse_args().jobs) as pool:
        list(pool.map(verify,range(GROUPS)))
