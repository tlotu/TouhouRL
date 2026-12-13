"""Replay lost completions and compare each first change to the teacher condition."""
import torch

from scripts.audit_leaf_regressions import student_path
from scripts.audit_sequence_pilot_handoffs import inspect
from scripts.distill_right_swap import DEST, OUT, TeacherAudit, digest, episodes, fingerprint, load_worker, models, read, save


def main():
    torch.set_num_threads(1)
    frozen = read(OUT/'frozen.json')
    report = read(OUT/'report.json')
    if (report['frozen'] != digest(OUT/'frozen.json') or frozen['checkpoint'] != digest(OUT/'student.pt')
            or frozen['parent_plan'] != digest(DEST/'frozen.json')):
        raise ValueError('Frozen models differ')
    parent = models()[1]
    student = models()[1]
    student.load_state_dict(torch.load(OUT/'student.pt', weights_only=True))
    policies = dict(baseline=parent, student=student)
    worker = load_worker()
    losses = [c for c in report['paths'] if c['parent']['outcome'] == 'trace_end'
              and c['candidate']['outcome'] != 'trace_end']
    rows = []
    for name in ('reuse','held'):
        archive = read(OUT/('reuse-states.json' if name == 'reuse' else 'held-all-held.json'))
        for ep in episodes(name):
            for c in (p for p in losses if p['source'] == name and p['group'] == fingerprint(ep)):
                case = dict(source=name, episode=ep.number, start=c['start'], delay=c['delay'],
                            baseline=c['parent'], student=c['candidate'])
                row = inspect(ep, worker, case, None, policies, env_class=TeacherAudit)
                trials = student_path(ep, worker, case, policies)['trials']
                if (trials[0]['frame'] != row['root']['frame']
                        or any(trials[0][k] != row['prefixes'][0][k] for k in ('end','outcome'))):
                    raise ValueError('First intervention mismatch')
                triggers = [r['frame'] for r in archive['rows'] if (r['group'],r['start'],r['delay'])
                            == (c['group'],c['start'],c['delay'])]
                rows.append(dict(**row, teacher_frames=triggers, single_corrections=trials))
                print(name, row['root']['frame'], row['reverse_once'], row['prefixes'][-1], flush=True)
    if len(rows) != len(losses):
        raise ValueError('Missing regression')
    save(OUT/'lost-completions.json', dict(report=digest(OUT/'report.json'), cases=rows))


if __name__ == '__main__':
    main()
