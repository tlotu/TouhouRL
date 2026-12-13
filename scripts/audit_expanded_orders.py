"""Cross the first changed action and isolate right/idle edits on three archived paths."""
import torch

from scripts.audit_departure_handoffs import start_forced_hold
from scripts.audit_protected_departures import branch
from scripts.audit_sequence_pilot_handoffs import advance, decision, finish, match_state, selected
from scripts.audit_training_escape import fork_env
from scripts.distill_right_protection import RUN_DIR
from scripts.distill_right_swap import TeacherAudit, anchor_at, digest, episodes, fingerprint, load_worker, models, prepare, read, save


def apply_choice(env, action):
    if action is None:
        if selected(env) is not None:
            raise ValueError('Unexpected stop')
        _, _, done, _, info = env.step(0)
        if not done:
            raise ValueError('Expected terminal state')
        return env, info['outcome']
    if selected(env) != action:
        env = start_forced_hold(env, action, env.fixed_delay)
    return env, advance(env, action)


def limited(root, *, use_expanded_for_pair):
    left, right = [fork_env(e) for e in root]
    changes = []
    while True:
        match_state(left,right)
        a,b = selected(left),selected(right)
        pair = {a,b} == {0,3}
        take_new = pair == use_expanded_for_pair
        action = b if take_new else a
        if a != b:
            changes.append(dict(frame=left.frame, parent=a, expanded=b, chosen=action))
        if action is None:
            stop = right if take_new else left
            _, reason = apply_choice(stop, None)
            return dict(end=stop.frame, outcome=reason, changes=changes)
        left, outcome = apply_choice(left, action)
        right, reason = apply_choice(right, action)
        if outcome != reason:
            raise ValueError('Matched holds differ')
        if reason:
            return dict(end=right.frame, outcome=reason, changes=changes)


def inspect(ep, worker, case, nets, training):
    delay = case['delay']
    anchor = anchor_at(ep,worker,case)
    envs = [prepare(anchor,m,None,delay,env_class=TeacherAudit) for m in nets]
    left,right = envs
    while True:
        match_state(left,right)
        a,b = selected(left),selected(right)
        if a != b:
            break
        if a is None or advance(left,a) or advance(right,b):
            raise ValueError('Missing divergence')
    if left.student_input.tolist() != right.student_input.tolist():
        raise ValueError('Input mismatch')
    arms = {}
    for name,env in zip(('parent','expanded'),envs,strict=True):
        if finish(fork_env(env)) != case[name]:
            raise ValueError('Archived path differs')
        arms[name] = {}
        for tag,action in [('parent',a),('expanded',b)]:
            if action is not None:
                result = branch(env,action,delay,{})
                if name == tag and any(result[k] != case[name][k] for k in result):
                    raise ValueError('Natural intervention differs')
                arms[name][tag] = result
    matches = [r['direct'] for r in training if r['group'] == case['group'] and r['frame'] == left.frame
               and r['features'] == left.student_input.tolist()]
    return dict(**case, root=dict(frame=left.frame,parent=decision(left),expanded=decision(right),
                                  training_labels=matches), continuations=arms,
                only_right_idle=limited(envs,use_expanded_for_pair=True),
                except_right_idle=limited(envs,use_expanded_for_pair=False))


def main():
    torch.set_num_threads(1)
    frozen = read(RUN_DIR/'frozen.json')
    weights = RUN_DIR/'expanded.pt'
    if digest(weights) != frozen['checkpoints']['expanded'] or digest(RUN_DIR/'training.json') != frozen['training']:
        raise ValueError('Frozen inputs changed')
    parent, expanded = [models()[1] for _ in range(2)]
    expanded.load_state_dict(torch.load(weights,weights_only=True))
    worker, rows = load_worker(), []
    training = read(RUN_DIR/'training.json')['rows']
    for source in ('held','reuse'):
        archive = read(RUN_DIR/f'{source}.json')
        if archive['frozen'] != digest(RUN_DIR/'frozen.json'):
            raise ValueError('Control models differ')
        ep, = (ep for ep in episodes(source) if ep.number == 3)
        for case in archive['paths']:
            if case['group'] != fingerprint(ep) or case['start'] != 0 or (source == 'reuse' and case['delay'] != 0):
                continue
            result = inspect(ep,worker,case,[parent,expanded],training)
            rows.append(dict(source=source, **result))
            print(source,case['delay'],result['root']['frame'],result['only_right_idle']['end'],
                  result['except_right_idle']['end'],flush=True)
    if len(rows) != 3:
        raise ValueError('Incomplete cohort')
    save(RUN_DIR/'divergences.json',dict(frozen=digest(RUN_DIR/'frozen.json'),cases=rows))


if __name__ == '__main__':
    main()
