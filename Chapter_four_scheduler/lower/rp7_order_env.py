"""RP7 isolated workstation-order environments.

The B0 arm uses the production QualityStationEnv unchanged. B2 changes only
the turn order after a complete workstation round; identities, candidate
indices, 31-dimensional observations, masks, EventEnv and rewards remain
unchanged.
"""
from __future__ import annotations

import random
import numpy as np
from engine import ActionError
from validation.consistency import check_schedule
from .quality import QualityStationEnv


class RotatingQualityStationEnv(QualityStationEnv):
    """B2: rotate the first workstation after each complete micro-decision round."""

    order_version = 'rp7-b2-round-rotation-v1'

    def reset(self):
        # StationEnv.__init__ calls reset before the first observation; expose
        # canonical order early so QualityStationEnv.local_observation works.
        self.turn_order = tuple(self.station_ids)
        result = super().reset()
        self.turn_order = tuple(self.station_ids)
        self.order_history = [list(self.turn_order)]
        return result

    @property
    def agent_id(self):
        return self.turn_order[self.cursor]

    def action_mask(self):
        mask = np.zeros(self.max_actions, dtype=bool)
        if self.terminated:
            return mask
        starts, future = self._context()
        mask[0] = True
        for n, q in enumerate(self.candidates[self.agent_id], 1):
            mask[n] = q.id in starts
        later = any(q.id in starts for station in self.turn_order[self.cursor + 1:]
                    for q in self.candidates[station])
        if not future and not self.round_started and mask[1:].any() and not later:
            mask[0] = False
        return mask

    def _rotate(self):
        if not self.station_ids:
            return
        shift = self.round_index % len(self.station_ids)
        self.turn_order = self.station_ids[shift:] + self.station_ids[:shift]
        self.order_history.append(list(self.turn_order))

    def step(self, action):
        if self.terminated:
            raise ActionError('EPISODE_FINISHED', 'All stages actually completed')
        mask = self.action_mask()
        if type(action) is not int or not 0 <= action < self.max_actions or not mask[action]:
            raise ActionError('INVALID_STATION_ACTION', 'Action violates current B2 mask')
        station, now, version = self.agent_id, self.event_env.now, self.event_env.state_version
        alternative = None
        if action:
            alternative = self.candidates[station][action - 1]
            starts, _ = self._context()
            self.event_env.step(starts[alternative.id])
            self.round_started = True
        self.cursor += 1
        advanced = False
        if self.cursor == len(self.turn_order):
            self.cursor = 0
            self.round_index += 1
            if not self.round_started:
                self.event_env.advance_to_next_event()
                advanced = True
            self.round_started = False
            self._rotate()
        done = self.terminated
        checked = check_schedule(self.instance, self.event_env.get_schedule()).require_valid() if done else None
        reward = -checked.Cmax / self.reward_scale if done else 0.0
        info = dict(agent_id=station, round=self.round_index, time=now,
                    next_time=self.event_env.now, dt=self.event_env.now - now,
                    action=action, action_kind='START' if action else 'PASS',
                    alternative_id=alternative.id if alternative else None,
                    stage_id=alternative.stage_id if alternative else None,
                    mask=mask.tolist(), state_version_before=version,
                    state_version_after=self.event_env.state_version,
                    global_advance=advanced, reward=reward, terminal=done,
                    order=list(self.turn_order))
        self.decisions.append(info)
        return reward, done, info


def make_order_env(instance, order):
    if order == 'B0':
        return QualityStationEnv(instance)
    if order == 'B2':
        return RotatingQualityStationEnv(instance)
    raise ValueError(f'Unknown RP7 order {order}')
