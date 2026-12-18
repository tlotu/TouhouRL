"""Run the frozen gate on observed states without controlling inputs."""
from scripts.blind_wait_stop import PLAN, consume, digest, gate_class, read, weights
from scripts.budget_fallback import search_ranked


class SequentialShadow:
    def __init__(self, models, mode='sequential'):
        self.models = models
        self.chunk, self.cap = {'sequential':(1,9), 'batch-five':(3,5)}[mode]
        self.reset()

    def reset(self):
        cls = gate_class(self.models['proposal'], 'next_safe', self.models['student'], [])
        self.gate = cls.__new__(cls)
        self.gate.audit = []

    def __call__(self, scene, belief, ranking, frame, features, history):
        gate = self.gate
        if history is None:
            gate.audit = []
        gate.frame, gate.student_input, gate.previous_input = frame, features, history
        details = dict(frame=frame)
        choices, checked = search_ranked(scene, belief, ranking[:self.cap],
                                         lambda g:gate._select(g, details), details, self.chunk)
        if details.get('changed'):
            consume(gate, {}, gate.stage+1)
            if gate.stage == 2:
                gate.coef = None
        gate.audit = [details]
        return choices, checked, dict(pair_edges=details['pair_edges'], pair_ms=details['pair_ms'],
                                      extra_ms=details.get('extra_ms',0.), fallback=details.get('fallback',[]),
                                      ranking=ranking, changes=gate.stage, skipped=gate.skipped)


def frozen_shadow(worker, mode='sequential'):
    parent, models = weights()
    if worker != models['worker'] or models != read(PLAN)['models']:
        raise ValueError('Frozen shadow inputs changed')
    shadow = SequentialShadow(models,mode)
    config = dict(plan=digest(PLAN), chunk=shadow.chunk, depth=2, pair=2, gate='next_safe')
    if shadow.cap < 9:
        config['cap'] = shadow.cap
    return parent, shadow, dict(budget_student_shadow=models['parent'], sequential_shadow=config)
