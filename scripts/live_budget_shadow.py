"""Time the frozen two-proposal student alongside the live baseline controller."""
from time import perf_counter

import numpy as np
import torch

from agent.boundary_control import feasible_actions
from agent.budget_ranker import direction_features
from agent.direction_buffer import DirectionBuffer
from agent.forward_model import scene_from_observation
from agent.laser_evaluation import LaserEvaluationCommitment
from agent.replay_hrl import HOLD, SCALE
from agent.risk_control import canonical_risk_observation
from agent.short_planner import VECTORS
from scripts.analyze_input_switch import TOLERANCE
from scripts.evaluate_replay_budget import small_search


class ShadowInputTracker:
    """Track observed input and allow a new shadow estimate after steady motion."""

    def __init__(self):
        self.belief = frozenset([DirectionBuffer()])
        self.source = 'reset'
        self.previous = None
        self.steady_frames = 0

    def observe(self, scene, row):
        action = row['action']
        frames = row['info']['delta_frames']
        end = (np.asarray(row['next_observation']['player'][:2], dtype=np.float32) + 1.) * SCALE
        start = np.asarray(scene.player)
        xmin, xmax, ymin, ymax = scene.bounds
        lower, upper = np.array([xmin, ymin]), np.array([xmax, ymax])
        if self.belief:
            matches = set()
            for queue in self.belief:
                for delay in (0, 1):
                    moves, tail = queue.advance(action, frames, delay)
                    point = start
                    for move in moves:
                        point = np.clip(point + scene.speed * VECTORS[move], lower, upper)
                    if np.linalg.norm(point - end) <= TOLERANCE:
                        matches.add(tail)
            self.belief = frozenset(matches)
            event = None if matches else 'lost'
            if not matches:
                self.source = 'unknown'
                self.steady_frames = 0
        else:
            # Require three full unchanged two-frame samples away from clipping.
            # This is an inferred empty queue, used only by the shadow.
            timing = row['info']['timing']
            dispatch = timing.get('input_dispatch') or {}
            margin = 2 * scene.speed + TOLERANCE
            steady = (frames == 2 and self.previous == action == timing['previous_action']
                      and dispatch.get('events') == []
                      and np.all(np.minimum(start, end) > lower + margin)
                      and np.all(np.maximum(start, end) < upper - margin)
                      and np.linalg.norm(end - start - frames * scene.speed * VECTORS[action]) <= TOLERANCE)
            self.steady_frames = self.steady_frames + frames if steady else 0
            event = None
            if self.steady_frames >= 6:
                self.belief = frozenset([DirectionBuffer(action, action)])
                self.source = 'steady_motion'
                event = 'reanchored'
        self.previous = action
        return event


class BudgetStudentShadow(LaserEvaluationCommitment):
    def __init__(self, *args, ranker, capture_started, feature_transform=None, fallback=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ranker = ranker
        self.capture_started = capture_started
        self.tracker = ShadowInputTracker()
        self.samples = []
        self.feature_transform = feature_transform
        self.fallback = fallback
        if fallback is not None and feature_transform is None:
            raise ValueError('Fallback needs the temporal student')
        self.previous_features = self.previous_frame = None

    def __call__(self, obs):
        action = super().__call__(obs)
        start = perf_counter()
        obs = canonical_risk_observation(obs)
        self.scene = scene_from_observation(obs)[0]
        self.read_start, self.read_duration = self.capture_started()
        belief = self.tracker.belief
        if self.last['commitment_active'] or not belief:
            self.last['budget_shadow'] = dict(status='held' if self.last['commitment_active'] else 'uncalibrated')
            return action
        allowed = feasible_actions(obs,HOLD)
        features = direction_features(self.scene,obs,belief,np.asarray(self.last['actor_logits']))
        if self.feature_transform is not None:
            continuous = self.previous_frame == self.since - HOLD
            history = self.previous_features if continuous else None
            self.previous_features, self.previous_frame = features, self.since
            features = self.feature_transform(features, history)
        prepared = perf_counter()
        with torch.inference_mode():
            scores = self.ranker(torch.from_numpy(features)).numpy()
        ranking = sorted(allowed,key=lambda a:(-scores[a],a))
        ranked = ranking[:2]
        inferred = perf_counter()
        extra = {}
        if self.fallback is None:
            choices,checked = small_search(self.scene,belief,ranked,2)
        else:
            choices,checked,extra = self.fallback(self.scene,belief,ranking,self.since,features,history)
        ready = perf_counter()
        self.last['budget_shadow'] = dict(status='measured',shortlist=ranked,checked=checked,
            proposed=choices[0].route.actions[0] if choices else None,
            features_ms=(prepared-start)*1000,rank_ms=(inferred-prepared)*1000,
            search_ms=(ready-inferred)*1000,
            read_to_ready_ms=None if self.read_start is None else (ready-self.read_start)*1000, **extra)
        if self.feature_transform is not None:
            self.last['budget_shadow']['has_previous_decision'] = continuous
        return action

    def annotate(self,row):
        if row['event']=='reset':
            self.tracker = ShadowInputTracker()
            if self.fallback is not None:
                self.fallback.reset()
            self.previous_features = self.previous_frame = None
        row = super().annotate(row)
        if row['event']!='transition':
            return row
        detail = row['budget_shadow']
        timing = row['info']['timing']
        if self.read_start is not None and detail['status']=='measured':
            total = 1000*(self.read_duration + timing['observation_age_seconds'] + timing['input_send_seconds'])
            detail['read_to_baseline_dispatch_ms'] = total
            self.samples.append(total)
        detail['queue_source'] = self.tracker.source
        detail['queue_event_after_step'] = self.tracker.observe(self.scene, row)
        if detail['queue_event_after_step'] == 'lost':
            self.previous_features = self.previous_frame = None
        return row

    def summary(self):
        result = super().summary()
        if self.samples:
            result['budget_shadow_dispatch'] = dict(count=len(self.samples),
                p95_ms=float(np.percentile(self.samples,95)),p99_ms=float(np.percentile(self.samples,99)),
                over_frame=sum(t>1000/60 for t in self.samples))
        return result
