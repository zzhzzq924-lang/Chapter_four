"""Sequentially factorized workstation actions on ONE shared EventEnv.

Sorted station IDs define deterministic within-round priority, not simultaneous
stale proposals. START is always committed by EventEnv; PASS has no direct clock
effect. Only a completed zero-START round can advance to a real event. If no
future event exists, the last station with a legal START cannot PASS. This safety
mask is exposed before sampling, never a post-hoc action replacement.
"""

from dataclasses import asdict
import numpy as np

from engine import ActionError, EventEnv, StartAction, WaitAction
from model import compile_alternatives
from validation.consistency import check_schedule


LOCAL_FEATURES = (
    'pass', 'stage_rank', 'duration', 'H', 'R', 'HR', 'worker_rank',
    'robot_rank', 'station_rank', 'NOT_READY', 'READY', 'RUNNING',
    'COMPLETED', 'predecessor_completion', 'predecessor_remaining',
    'order_release_remaining', 'station_remaining', 'worker_remaining',
    'robot_remaining', 'object_remaining', 'object_count', 'clock',
    'round_has_start',
)
STATUSES = ('NOT_READY', 'READY', 'RUNNING', 'COMPLETED')


class StationEnv:
    protocol = 'l1-sorted-station-sequential-refresh-v1'

    def __init__(self, instance):
        compiled = compile_alternatives(instance)
        if len(instance.factories) != 1:
            raise ValueError('L1 requires one factory; no upper allocation training')
        self.instance = instance
        self.station_ids = tuple(sorted(k.id for k in instance.stations))
        self.stage_ids = tuple(sorted(s.id for s in instance.stages))
        self.stages = {s.id: s for s in instance.stages}
        self.orders = {o.id: o for o in instance.orders}
        self.candidates = {k: tuple(sorted((q for q in compiled.alternatives if q.station_id == k), key=lambda q: q.id)) for k in self.station_ids}
        self.max_actions = 1 + max(map(len, self.candidates.values()))
        self.worker_ids = tuple(sorted(h.id for h in instance.workers))
        self.robot_ids = tuple(sorted(r.id for r in instance.robots))
        self.resources = tuple([('WORKER', h) for h in self.worker_ids] +
                               [('ROBOT', r) for r in self.robot_ids] +
                               [('STATION', k) for k in self.station_ids] +
                               [('OBJECT', g) for g in sorted(instance.object_ids)])
        # A deterministic serial feasible-duration scale, not a surrogate reward.
        self.reward_scale = max(1, max(o.release_time for o in instance.orders) +
                                sum(max(q.duration for q in compiled.alternatives if q.stage_id == s) for s in self.stage_ids))
        self.event_env = EventEnv(instance)
        self.reset()

    @property
    def terminated(self):
        return self.event_env.terminated

    @property
    def agent_id(self):
        return self.station_ids[self.cursor]

    def reset(self):
        self.event_env.reset(self.instance)
        self.cursor, self.round_started, self.round_index = 0, False, 0
        self.decisions = []
        return self.observe()

    def _context(self):
        legal = self.event_env.get_legal_actions()
        starts = {a.alternative_id: a for a in legal if isinstance(a, StartAction)}
        future = any(isinstance(a, WaitAction) for a in legal)
        return starts, future

    def action_mask(self):
        mask = np.zeros(self.max_actions, dtype=bool)
        if self.terminated:
            return mask
        starts, future = self._context()
        mask[0] = True
        for i, q in enumerate(self.candidates[self.agent_id], 1):
            mask[i] = q.id in starts
        later = any(q.id in starts for k in self.station_ids[self.cursor + 1:] for q in self.candidates[k])
        if not future and not self.round_started and mask[1:].any() and not later:
            mask[0] = False
        return mask

    def _remaining(self):
        now = self.event_env.now
        return {(o.resource.kind, o.resource.id): o.end - now
                for o in self.event_env.get_resource_occupations() if o.start <= now < o.end}

    @staticmethod
    def _rank(value, ids):
        return (ids.index(value) + 1) / len(ids) if value is not None else 0.0

    def local_observation(self):
        """Own candidates, predecessors and relevant shared resource availability.

        Does not include other stations' queues or the central feature vector.
        Masks are supplied by the shared safety coordinator, as in masked PPO.
        """
        snap = self.event_env.snapshot()
        statuses, now, scale = snap['statuses'], self.event_env.now, self.reward_scale
        records = {r['stage_id']: r for r in snap['records']}
        remaining = self._remaining()
        k = self.agent_id
        rows = np.zeros((self.max_actions, len(LOCAL_FEATURES)), dtype=np.float32)
        rows[0, 0] = 1
        rows[0, 8] = self._rank(k, self.station_ids)
        rows[0, 16] = remaining.get(('STATION', k), 0) / scale
        rows[0, 21:] = (now / scale, float(self.round_started))
        for i, q in enumerate(self.candidates[k], 1):
            s = self.stages[q.stage_id]
            pred = s.predecessors
            rows[i] = [0, self._rank(s.id, self.stage_ids), q.duration / scale,
                       float(q.mode == 'H'), float(q.mode == 'R'), float(q.mode == 'HR'),
                       self._rank(q.worker_id, self.worker_ids), self._rank(q.robot_id, self.robot_ids),
                       self._rank(k, self.station_ids), *[float(statuses[s.id] == v) for v in STATUSES],
                       sum(statuses[p] == 'COMPLETED' for p in pred) / max(1, len(pred)),
                       max((max(0, records.get(p, {}).get('end', now) - now) for p in pred), default=0) / scale,
                       max(0, self.orders[s.order_id].release_time - now) / scale,
                       remaining.get(('STATION', k), 0) / scale,
                       remaining.get(('WORKER', q.worker_id), 0) / scale,
                       remaining.get(('ROBOT', q.robot_id), 0) / scale,
                       max((remaining.get(('OBJECT', g), 0) for g in s.object_ids), default=0) / scale,
                       len(s.object_ids) / max(1, len(self.instance.object_ids)), now / scale, float(self.round_started)]
        return rows

    def global_observation(self):
        """Factory-wide dynamic state and fixed DAG/candidate description for V(s)."""
        snap, scale = self.event_env.snapshot(), self.reward_scale
        records = {r['stage_id']: r for r in snap['records']}
        features = [self.event_env.now / scale, self.cursor / len(self.station_ids), float(self.round_started)]
        for sid in self.stage_ids:
            s, r = self.stages[sid], records.get(sid, {})
            features += [float(snap['statuses'][sid] == v) for v in STATUSES]
            features += [r.get('start', -1) / scale, r.get('end', -1) / scale, self.orders[s.order_id].release_time / scale]
            features += [float(p in s.predecessors) for p in self.stage_ids]
            features += [float(g in s.object_ids) for g in sorted(self.instance.object_ids)]
        remaining = self._remaining()
        features += [remaining.get(r, 0) / scale for r in self.resources]
        for k in self.station_ids:
            for q in self.candidates[k]:
                features += [self._rank(q.stage_id, self.stage_ids), self._rank(k, self.station_ids),
                             self._rank(q.worker_id, self.worker_ids), self._rank(q.robot_id, self.robot_ids),
                             float(q.mode == 'H'), float(q.mode == 'R'), float(q.mode == 'HR'), q.duration / scale]
        return np.asarray(features, dtype=np.float32)

    def observe(self):
        return self.local_observation(), self.global_observation(), self.action_mask()

    def action_for_stage(self, stage_id, alternative_id=None):
        choices = [i for i, q in enumerate(self.candidates[self.agent_id], 1) if q.stage_id == stage_id and
                   (alternative_id is None or q.id == alternative_id) and self.action_mask()[i]]
        if not choices:
            raise ValueError(f'No legal candidate for {stage_id} at {self.agent_id}')
        return choices[0]

    def step(self, action):
        if self.terminated:
            raise ActionError('EPISODE_FINISHED', 'All stages actually completed')
        mask = self.action_mask()
        if type(action) is not int or not 0 <= action < self.max_actions or not mask[action]:
            raise ActionError('INVALID_STATION_ACTION', 'Action violates current station mask')
        sid, now, version = self.agent_id, self.event_env.now, self.event_env.state_version
        alternative = None
        if action:
            alternative = self.candidates[sid][action - 1]
            # Obtain fresh EventEnv token after every earlier successful START.
            starts, _ = self._context()
            self.event_env.step(starts[alternative.id])
            self.round_started = True
        self.cursor += 1
        advanced = False
        if self.cursor == len(self.station_ids):
            self.cursor = 0
            self.round_index += 1
            if not self.round_started:
                # A real future completion/release, or a genuine engine error.
                self.event_env.advance_to_next_event()
                advanced = True
            self.round_started = False
        done = self.terminated
        checked = check_schedule(self.instance, self.event_env.get_schedule()).require_valid() if done else None
        reward = -checked.Cmax / self.reward_scale if done else 0.0
        info = dict(agent_id=sid, round=self.round_index, time=now, next_time=self.event_env.now,
                    dt=self.event_env.now - now, action=action, action_kind='START' if action else 'PASS',
                    alternative_id=alternative.id if alternative else None,
                    stage_id=alternative.stage_id if alternative else None,
                    mask=mask.tolist(), state_version_before=version,
                    state_version_after=self.event_env.state_version,
                    global_advance=advanced, reward=reward, terminal=done)
        self.decisions.append(info)
        return reward, done, info

    def result(self):
        if not self.terminated:
            raise ValueError('Cannot reward or export incomplete schedule')
        checked = check_schedule(self.instance, self.event_env.get_schedule()).require_valid()
        return dict(Cmax=checked.Cmax, valid=checked.valid, complete=True,
                    schedule=self.event_env.get_schedule().to_dict(),
                    events=[asdict(e) for e in self.event_env.get_trace()],
                    occupations=[asdict(o) for o in self.event_env.get_resource_occupations()],
                    decisions=self.decisions, metrics=self.event_env.get_metrics().to_dict(),
                    validation_scope='Existing independent final-record checker; not trace audit or optimality proof')
