"""Check a five-action cap against full sequential fallback on identical states."""
from copy import copy

import torch

from scripts.profile_sequential_search import (
    OUT, PLAN, anchor_at, compact, digest, load_worker, prepare, previous, profiled,
    read, run, save, training, weights,
)
from scripts.report_sequential_search import cost, limited


MODES = [(1,9),(1,5),(3,5),(7,9)]


def compare(states):
    events = []
    for state, obs, original, choices in states:
        results = {f'{chunk}-{cap}':[] for chunk,cap in MODES}
        for i in range(8):
            offset = i%len(MODES)
            for chunk,cap in MODES[offset:]+MODES[:offset]:
                env = copy(state)
                env.audit, env.chunk, env.fallback_rank_cap = state.audit.copy(), chunk, cap
                actual, checked, _ = env._plan_options(obs)
                d = env.audit[-1]
                if env.full_ranking != state.full_ranking or checked > 10*cap:
                    raise ValueError('Changed ranking or budget')
                if cap == 5 or choices:
                    if ([c.route.actions for c in actual] != [c.route.actions for c in choices]
                            or original.get('geometry') != d.get('geometry')):
                        raise ValueError('Changed reachable proposal')
                elif actual and actual[0].route.actions[0] in env.full_ranking[:5]:
                    raise ValueError('Missing capped action')
                results[f'{chunk}-{cap}'].append(compact(d))
        events.append(dict(frame=state.frame, found=bool(choices), trials=results))
    return events


def main():
    torch.set_num_threads(1)
    worker = load_worker()
    parent, models = weights()
    if models != read(PLAN)['models']:
        raise ValueError('Model mismatch')
    for name, cases in [('train',training()), ('previous',previous(models))]:
        path = OUT/f'fallback-{name}-001.json'
        expected = read(path)['paths']
        rows, events = [], []
        for (ep,case,nets,_), ref in zip(cases,expected,strict=True):
            if (ep.source,ep.number,case['start'],case['delay']) != tuple(
                    ref[k] for k in ('source','episode','start','delay')):
                raise ValueError('Changed path order')
            cls = profiled(nets,3,5)
            cls.snapshots = []
            env = prepare(anchor_at(ep,worker,case),parent,None,case['delay'],env_class=cls)
            result = run(env)
            if ((result['frames'],result['outcome']=='trace_end') != limited(ref,5)
                    or result['actions'] != ref['sequential']['actions'][:len(result['actions'])]
                    or result['peak'] > 50):
                mismatch = next(((a,b) for a,b in zip(result['actions'],ref['sequential']['actions'])
                                 if a!=b),None)
                raise ValueError((name,len(rows),case['start'],case['delay'],limited(ref,5),
                                  result['frames'],result['outcome'],result['peak'],mismatch,
                                  result['fallback'],ref['sequential']['fallback']))
            trials = compare(cls.snapshots)
            events.extend(trials)
            rows.append(dict(**result, samples=[compact(d) for d in env.audit], matched=trials))
            if len(rows)%8 == 0:
                print(name,len(rows),len(events),flush=True)
        timings = {mode:cost([d for event in events for d in event['trials'][mode]])
                   for mode in events[0]['trials']}
        samples = [s for r in rows for s in r['samples']]
        print(name, {k:v['p95'] for k,v in timings.items()},flush=True)
        save(OUT/f'fallback-five-{name}-001.json', dict(reference=digest(path), matched=timings,
             all=cost(samples), fallback=cost([s for s in samples if 'fallback' in s]), paths=rows))


if __name__ == '__main__':
    main()
