"""Diagnose the opposite delay outcomes using only the original legal shortlist."""
import torch

from scripts.audit_departure_stop_recovery import stop_state
from scripts.audit_leaf_regressions import follow_student
from scripts.audit_protected_departures import branch
from scripts.audit_sequence_pilot_handoffs import selected
from scripts.distill_right_idle_scores import OUT, TeacherAudit, anchor_at, digest, episodes, fingerprint, load_nets
from scripts.distill_right_idle_scores import load_worker, prepare, read, save


def inspect(anchor, case, nets, natural, other):
    delay = case['delay']
    left,right = [prepare(anchor,nets[k],None,delay,env_class=TeacherAudit) for k in (other,natural)]
    rows, cache = [], {}

    def probe(alt, env):
        if {selected(alt),selected(env)} != {0,3} or set(env.full_ranking[:2]) != {0,3}:
            raise ValueError('Expected disagreement within the fixed pair')
        x = torch.from_numpy(env.student_input)
        with torch.inference_mode():
            base = nets['parent'](x)
            raw = nets['adjusted'](x)
        row = dict(frame=env.frame, position=env.position.tolist(), **stop_state(env),
                   action=selected(env), alternate=selected(alt), geometry=env.audit[-1]['geometry'],
                   raw_margin=float(raw[3]-raw[0]), parent_margin=float(base[3]-base[0]),
                   alternate_once=branch(env,selected(alt),delay,cache))
        if not rows:
            arms = {}
            for policy, root in ((natural,env),(other,alt)):
                arms[policy] = {a:[branch(root,a,lag,{}) for lag in (0,1)] for a in (0,3)}
                control = arms[policy][selected(root)][delay]
                if any(control[k] != case[policy][k] for k in control):
                    raise ValueError('Unmodified control differs')
            row['crossed'] = arms
        rows.append(row)

    result = follow_student(left,right,probe)
    if any(result[k] != case[natural][k] for k in result):
        raise ValueError('Full trajectory differs')
    return rows


def main():
    torch.set_num_threads(1)
    archive = OUT/'held.json'
    data = read(archive)
    if data['checkpoint'] != digest(OUT/'student.pt'):
        raise ValueError('Archive differs')
    ep, = (e for e in episodes('held') if e.number == 3)
    nets,worker,rows = load_nets(),load_worker(),[]
    for case in data['paths']:
        if case['group'] != fingerprint(ep) or case['start'] != 0:
            continue
        anchor = anchor_at(ep,worker,case)
        scans = {n:inspect(anchor,case,nets,n,o) for n,o in [('parent','preserved'),('preserved','parent')]}
        if scans['parent'][0]['crossed'] != scans['preserved'][0]['crossed']:
            raise ValueError('First crossing differs')
        rows.append(dict(delay=case['delay'],scans=scans))
        print(case['delay'],[(k,len(v)) for k,v in scans.items()],flush=True)
    if len(rows) != 2:
        raise ValueError('Missing delay')
    save(OUT/'delay-scans.json',dict(archive=digest(archive),rows=rows))


if __name__ == '__main__':
    main()
