"""Exploratory wait/stop comparison retaining the skipped proposal's six features."""
from scripts.distill_wait_stop import MODEL, OUT, condition, decide, digest, fit, metrics, paired, read, save


ARMS = ('history_safe','history_equal')
SOURCE = OUT/'wait-stop-summary.json'


def inputs(row):
    def event(arm):
        gate = row['audit'][arm]['gate']
        return gate[0]['event'] if gate else None
    return paired(event('first_safe'),event('next_safe'))


def compare():
    base = read(MODEL)
    roots = []
    for name,checksum in base['labels'].items():
        if digest(OUT/name)!=checksum:
            raise ValueError('Training data changed')
        episode = read(OUT/name)
        roots.extend(dict(group=episode['group'],**r) for r in episode['roots'])
    checks = base['checks']
    for key in sorted({r['fingerprint'] for r in checks}):
        train = [r for r in roots if r['group']!=key]
        models = {a:fit(train,a) for a in ARMS}
        for row in checks:
            if row['fingerprint']==key:
                event = paired(row['first'],row['next'])
                condition(row,{a:decide(m,event) for a,m in models.items()})
    models = {a:fit(roots,a) for a in ARMS}
    data = read(SOURCE)
    if data['frozen']!=digest(MODEL):
        raise ValueError('Reference changed')
    rows = data['paths']
    # Both observed proposals use the parent prefix. Waiting and stopping exhaust
    # the possible outcomes after this one decision, including the no-proposal case.
    for row in rows:
        event = inputs(row)
        if event is None and row['wait']!=row['stop']:
            raise ValueError('Different outcomes without a next proposal')
        condition(row,{a:decide(m,event) for a,m in models.items()})
    result = dict(reference=digest(SOURCE),models=models,held_out=metrics(checks,ARMS),totals=metrics(rows,ARMS),
                  by_delay=[metrics([r for r in rows if r['delay']==d],ARMS) for d in (0,1)],
                  paths=[{k:r[k] for k in ('fingerprint','source','episode','start','delay','gates',*ARMS)}
                         for r in rows],
                  note='Post hoc feature comparison on already verified wait and stop outcomes.')
    save(OUT/'wait-stop-history.json',result)
    print(result['held_out'],result['totals'])


if __name__=='__main__':
    compare()
