"""Batch the original 36 actor features across all same-station alternatives.

Inference only. EventEnv transitions, action masks, network inputs (including
illegal rows), dispatch order, search and schedule validation are unchanged.
"""
from collections import Counter, defaultdict
from contextlib import contextmanager

import numpy as np

from engine.calendars import required_resources
from lower.env import STATUSES
from lower.f3_release_env import ReleaseStationEnv
from lower.f3_release_features import dag_index, _durations
from lower.f3_release_policy import FEATURES, FEATURE_VERSION


class ActorEnv(ReleaseStationEnv):
    def reset(self):
        if FEATURE_VERSION != "f3-dag-descendant-release-lookahead-v2" or len(FEATURES) != 36:
            raise RuntimeError("Unsupported release feature version")
        self._legal_version = None
        self._indexed = False
        self._observation_key = None
        return super().reset()

    def _context(self):
        # START, WAIT and reset advance state_version. A station PASS alone
        # does not. The station-specific PASS rule stays in action_mask().
        v = self.event_env.state_version
        if v != self._legal_version:
            self._legal = super()._context()
            self._legal_version = v
        return self._legal

    def _index(self):
        self._min = _durations(self)
        _, self._topo, self._desc = dag_index(self.instance)
        self._resources = {r: i for i, r in enumerate(self.resources)}
        self._hr = defaultdict(list)
        self._keys = {}
        self._counts = Counter()
        self._uses = defaultdict(Counter)
        self._static = {}
        self._virtual = {}
        for q in self.instance.alternatives:
            keys = tuple((k.kind, k.id) for k in required_resources(self.stages[q.stage_id], q))
            self._keys[q.id] = [self._resources[k] for k in keys]
            for k in keys:
                self._counts[k] += 1
                self._uses[q.stage_id][k] += 1
            if q.mode == "HR":
                self._hr[q.stage_id].append(self._keys[q.id])
        scale = self.reward_scale
        for k, qs in self.candidates.items():
            rows = np.zeros((self.max_actions, 36), dtype=np.float32)
            rows[0, 0] = 1
            rows[:len(qs)+1, 8] = self._rank(k, self.station_ids)
            indices = defaultdict(list)
            for i, q in enumerate(qs, 1):
                s = self.stages[q.stage_id]
                indices[s.id].append(i)
                rows[i, 1:8] = (self._rank(s.id, self.stage_ids), q.duration/scale,
                                q.mode == "H", q.mode == "R", q.mode == "HR",
                                self._rank(q.worker_id, self.worker_ids),
                                self._rank(q.robot_id, self.robot_ids))
                rows[i, 20] = len(s.object_ids)/max(1, len(self.instance.object_ids))
                rows[i, 23] = q.duration/self._min[s.id]
            self._static[k] = rows
            self._virtual[k] = {s: np.asarray(ii) for s, ii in indices.items()}
        self._hr_load = sum("HR" in s.allowed_modes for s in self.stages.values()) / len(self.stages)
        self._indexed = True

    def _release(self, rows, qs, status, records, rem):
        # Column 0 is PASS (unchanged schedule). Each other column is a
        # separate virtual action. Never propagate a virtual state to EventEnv.
        k, now, scale = self.agent_id, self.event_env.now, self.reward_scale
        n = len(qs)+1
        ends = np.asarray([now]+[now+q.duration for q in qs], dtype=np.int64)
        available = np.tile([now+rem.get(r, 0) for r in self.resources], (n, 1))
        for i, q in enumerate(qs, 1):
            idx = self._keys[q.id]
            available[i, idx] = np.maximum(available[i, idx], ends[i])
        finish, ready = {}, {}
        for sid in self._topo:
            s = self.stages[sid]
            t = np.full(n, max(now, self.orders[s.order_id].release_time), dtype=np.int64)
            for pred in s.predecessors:
                np.maximum(t, finish[pred], out=t)
            ready[sid] = t
            if status[sid] in ("COMPLETED", "RUNNING"):
                end = np.full(n, records[sid].end, dtype=np.int64)
            else:
                end = t + self._min[sid]
            idx = self._virtual[k].get(sid)
            if idx is not None:
                end[idx] = ends[idx]
            finish[sid] = end
        targets = sorted(s for s in self._hr if status[s] in ("READY", "NOT_READY"))
        before, after, resource = {}, {}, {}
        for sid in targets:
            # min_j max(tech, release_j) == max(tech, min_j release_j)
            free = np.minimum.reduce([available[:, ids].max(axis=1) for ids in self._hr[sid]])
            after[sid] = np.maximum(ready[sid], free)
            resource[sid] = np.maximum(ready[sid][0], free)
            before[sid] = int(after[sid][0])
        nxt = self.event_env._next_time()
        live = len(self._context()[0])
        event = max(0, nxt-now)/scale if nxt is not None else 0.0
        for i, q in enumerate((None, *qs)):
            ids = [s for s in targets if q is None or s != q.stage_id]
            old = {s: before[s] for s in ids}
            new = {s: int(after[s][i]) for s in ids} if i else {}
            delta = {s: max(0, v-old[s]) for s, v in new.items()}
            extra = {s: max(0, int(resource[s][i])-old[s]) for s in new}
            size = len(ids)
            ds = delta.values()
            rows[i, 31:] = (max(ds, default=0)/scale,
                            (sum(ds)/size if size else 0.0)/scale,
                            sum(v > 0 for v in ds)/max(1, size),
                            max(0, min(old.values(), default=now)-now)/scale, event)
            self.last_release_detail[q.id if q else "PASS"] = dict(
                hr_targets=size, target_stage_ids=ids, tau_before=old, tau_after=new,
                delta=delta, resource_only_delta=extra, future_event=nxt is not None,
                next_event=nxt, live_start_count=live)

    def local_observation(self):
        if not self._indexed:
            self._index()
        e, k = self.event_env, self.agent_id
        key = (e.state_version, k, self.round_started)
        if key == self._observation_key:
            return self._last_rows.copy()
        # Read only the live state. Avoid serializing the full instance, trace
        # and calendar history for each candidate. No edits to the event kernel.
        now, scale, rem = e.now, self.reward_scale, self._remaining()
        status = {s: v.value for s, v in e._statuses.items()}
        records = e._records
        rows = self._static[k].copy()
        qs = self.candidates[k]
        rows[:len(qs)+1, 16] = rem.get(("STATION", k), 0)/scale
        rows[:len(qs)+1, 21:23] = now/scale, float(self.round_started)
        active = Counter()
        for sid in e.get_ready_stages():
            active.update(self._uses[sid])
        comp = {r: active[r]/v for r, v in self._counts.items()}
        remaining = sum(v in ("READY", "NOT_READY") for v in status.values())/len(status)
        busy = sum(v > 0 for v in rem.values())/max(1, len(self.resources))
        residual = {s: (0 if v == "COMPLETED" else max(0, records[s].end-now)
                        if v == "RUNNING" else self._min[s]) for s, v in status.items()}
        stage_rows = {}
        for sid in self._virtual[k]:
            s = self.stages[sid]
            pred = s.predecessors
            stage_rows[sid] = (
                (*[status[sid] == v for v in STATUSES],
                 sum(status[p] == "COMPLETED" for p in pred)/max(1, len(pred)),
                 max((max(0, records[p].end-now) if p in records else 0 for p in pred), default=0)/scale,
                 max(0, self.orders[s.order_id].release_time-now)/scale),
                max((rem.get(("OBJECT", g), 0) for g in s.object_ids), default=0)/scale,
                sum(residual[d] for d in self._desc[sid])/scale)
        for i, q in enumerate(qs, 1):
            h, r = ("WORKER", q.worker_id), ("ROBOT", q.robot_id)
            values, obj, load = stage_rows[q.stage_id]
            rows[i, 9:16] = values
            rows[i, 17:20] = rem.get(h, 0)/scale, rem.get(r, 0)/scale, obj
            rows[i, 24:31] = (load, remaining, self._hr_load, comp[("STATION", k)],
                              comp.get(h, 0), comp.get(r, 0), busy)
        self._release(rows, qs, status, records, rem)
        if not np.isfinite(rows).all():
            raise FloatingPointError("Invalid feature")
        self._last_rows = rows.copy()
        self._observation_key = key
        return rows

    def observe(self):
        # f4_adapters.lower_frozen only consumes local and mask for act().
        # This opt-in class must not be used for training.
        return self.local_observation(), None, self.action_mask()


@contextmanager
def inference_only():
    """Scope the adapter to one isolated, single-threaded inference process."""
    import torch
    from formal_benchmark import f4_adapters
    if torch.is_grad_enabled() or f4_adapters.ReleaseStationEnv is not ReleaseStationEnv:
        raise RuntimeError("Requires no_grad and the original F4 adapter")
    f4_adapters.ReleaseStationEnv = ActorEnv
    try:
        yield
    finally:
        f4_adapters.ReleaseStationEnv = ReleaseStationEnv
