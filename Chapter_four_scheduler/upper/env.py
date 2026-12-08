"""Sequential order-to-factory allocation with terminal real-execution reward."""

import numpy as np

from allocation.coordinator import FactoryCoordinator
from model import FactoryAssignment, feasible_factories_by_order

FEATURE_NAMES = ('progress', 'stage_fraction', 'h_fraction', 'r_fraction', 'hr_fraction', 'or_fraction',
                 'edge_fraction', 'release', 'factory_workers', 'factory_robots', 'factory_stations',
                 'worker_tags', 'robot_tags', 'station_tags', 'reachability', 'eligible', 'candidate_fraction',
                 'order_min_work', 'order_max_work', 'assigned_orders', 'assigned_stages', 'assigned_work', 'factory_fraction')


class AllocationEnv:
    def __init__(self, instance, reward_scale=None, *, lower_policy='fixed', lower_checkpoint=None):
        self.coordinator = FactoryCoordinator(instance, lower_policy=lower_policy, lower_checkpoint=lower_checkpoint)
        self.instance = instance
        self.feasible = feasible_factories_by_order(self.coordinator.compiled)
        self.factory_ids = tuple(f.id for f in instance.factories)
        self.orders = instance.orders
        self.reward_scale = float(reward_scale if reward_scale is not None else instance.time_upper_bound)
        if not np.isfinite(self.reward_scale) or self.reward_scale <= 0:
            raise ValueError('Positive finite reward scale required')
        self._q = self.coordinator.compiled.alternatives_by_stage
        self.reset()

    def reset(self):
        self.index, self.assignments, self.feedback = 0, {}, None
        return self.observation(), self.action_mask()

    @property
    def terminated(self):
        return self.index == len(self.orders)

    def action_mask(self):
        if self.terminated:
            return np.zeros(len(self.factory_ids), dtype=bool)
        return np.array([f in self.feasible[self.orders[self.index].id] for f in self.factory_ids], dtype=bool)

    def observation(self):
        if self.terminated:
            return np.zeros((len(self.factory_ids), len(FEATURE_NAMES)), dtype=np.float32)
        i, order = self.instance, self.orders[self.index]
        stages = [s for s in i.stages if s.order_id == order.id]
        n, horizon = len(i.stages), i.time_upper_bound
        rows = []
        for f in i.factories:
            hs = [h for h in i.workers if h.factory_id == f.id]
            rs = [r for r in i.robots if r.factory_id == f.id]
            ks = [k for k in i.stations if k.factory_id == f.id]
            times = [[q.duration for q in self._q[s.id] if q.factory_id == f.id] for s in stages]
            assigned = [s for s in i.stages if self.assignments.get(s.order_id) == f.id]
            # Proxy workload is an OBSERVATION ONLY, never the reward/Cmax.
            work = sum(min(q.duration for q in self._q[s.id] if q.factory_id == f.id) for s in assigned)
            row = [self.index / len(self.orders), len(stages) / n,
                   *[sum(set(s.allowed_modes) == set(modes) for s in stages) / len(stages) for modes in [('H',), ('R',), ('HR',), ('H', 'R')]],
                   sum(len(s.predecessors) for s in stages) / max(1, n * n), order.release_time / horizon,
                   len(hs) / max(1, len(i.workers)), len(rs) / max(1, len(i.robots)), len(ks) / max(1, len(i.stations)),
                   len({t for h in hs for t in h.capability_tags}) / 10,
                   len({t for r in rs for t in r.capability_tags}) / 10,
                   len({t for k in ks for t in k.capability_tags}) / 10,
                   sum(len(r.eligible_station_ids) for r in hs + rs) / max(1, (len(hs) + len(rs)) * len(ks)),
                   float(f.id in self.feasible[order.id]), sum(map(len, times)) / max(1, len(i.alternatives)),
                   sum(min(t) if t else 0 for t in times) / horizon,
                   sum(max(t) if t else 0 for t in times) / horizon,
                   sum(fid == f.id for fid in self.assignments.values()) / len(self.orders), len(assigned) / n,
                   work / horizon, 1 / len(i.factories)]
            rows.append(row)
        result = np.array(rows, dtype=np.float32)
        if result.shape[1] != len(FEATURE_NAMES) or not np.isfinite(result).all():
            raise RuntimeError('Invalid allocation features')
        return result

    def step(self, action):
        if self.terminated:
            raise ValueError('Allocation episode already complete')
        mask = self.action_mask()
        if type(action) is not int or not 0 <= action < len(mask) or not mask[action]:
            raise ValueError('Illegal factory action')
        proposed = dict(self.assignments)
        proposed[self.orders[self.index].id] = self.factory_ids[action]
        terminal = self.index + 1 == len(self.orders)
        feedback = self.coordinator.execute(FactoryAssignment(tuple(proposed.items()))) if terminal else None
        # Commit only after terminal execution/check succeeds.
        self.assignments, self.index, self.feedback = proposed, self.index + 1, feedback
        reward = -feedback.Cmax / self.reward_scale if terminal else 0.0
        return self.observation(), self.action_mask(), reward, terminal, feedback
