"""Deterministic single-factory event environment built on the B-stage schema.

START is a zero-time atomic microdecision. WAIT (also exposed as advance) moves
strictly to one real event time and drains all completions there before READY
states/new actions are exposed. Invalid actions never mutate state or trace.
"""

from dataclasses import asdict
import heapq

from model.alternatives import CompiledInstance, compile_alternatives, validate_assignment
from model.instance import FactoryAssignment
from model.records import EventRecord, ResourceKey, Schedule, ScheduleRecord, StageStatus, StepResult
from evaluation.metrics import compute_metrics
from .actions import ActionError, StartAction, WaitAction
from .calendars import ResourceCalendars, required_resources


class EventEnv:
    def __init__(self, instance=None, assignment=None):
        self._version = 0
        self._initialized = False
        if instance is not None:
            self.reset(instance, assignment)

    def reset(self, instance, assignment=None):
        source = instance.instance if isinstance(instance, CompiledInstance) else instance
        compiled = compile_alternatives(source)
        if len(source.factories) != 1:
            raise ActionError('UNSUPPORTED_SCOPE', 'C-stage EventEnv requires exactly one factory')
        factory = source.factories[0]
        if assignment is None:
            assignment = FactoryAssignment(tuple((o.id, factory.id) for o in source.orders))
        validate_assignment(compiled, assignment).raise_if_invalid()
        keys = [ResourceKey('WORKER', r.id) for r in source.workers]
        keys += [ResourceKey('ROBOT', r.id) for r in source.robots]
        keys += [ResourceKey('STATION', r.id) for r in source.stations]
        keys += [ResourceKey('OBJECT', b) for b in source.object_ids]
        calendars = ResourceCalendars(keys)
        # Commit reset only after input/scope/assignment validation.
        self._compiled, self._instance, self._assignment = compiled, source, assignment
        self._factory = factory.id
        self._stages = {s.id: s for s in source.stages}
        self._alternatives = {q.id: q for q in compiled.alternatives}
        self._orders = {o.id: o for o in source.orders}
        self._by_stage = compiled.alternatives_by_stage
        self._calendars = calendars
        self._now = 0
        self._version += 1  # Tokens from a previous reset remain stale.
        self._statuses = {s.id: StageStatus.NOT_READY for s in source.stages}
        self._records = {}
        self._end_events = []
        self._released_orders = set()
        self._events = []
        self._initialized = True
        self._emit('RESET')
        self._release_orders()
        self._refresh_ready()
        return self.snapshot()

    def _require_reset(self):
        if not self._initialized:
            raise ActionError('NOT_RESET', 'Reset an instance first')

    @property
    def now(self):
        self._require_reset()
        return self._now

    @property
    def state_version(self):
        return self._version

    @property
    def terminated(self):
        self._require_reset()
        return all(s == StageStatus.COMPLETED for s in self._statuses.values())

    def _emit(self, kind, stage_id=None, alternative_id=None, order_id=None, keys=()):
        self._events.append(EventRecord(len(self._events) + 1, self._now, self._version,
                                        kind, stage_id, alternative_id, order_id, tuple(keys)))

    def _release_orders(self):
        released = []
        for order in sorted(self._orders.values(), key=lambda o: o.id):
            if order.id not in self._released_orders and order.release_time <= self._now:
                self._released_orders.add(order.id)
                released.append(order.id)
                self._emit('ORDER_RELEASE', order_id=order.id)
        return tuple(released)

    def _refresh_ready(self):
        for sid, stage in sorted(self._stages.items()):
            if (self._statuses[sid] == StageStatus.NOT_READY and stage.order_id in self._released_orders
                    and all(self._statuses[p] == StageStatus.COMPLETED for p in stage.predecessors)):
                self._statuses[sid] = StageStatus.READY
                self._emit('READY', stage_id=sid)

    def get_ready_stages(self):
        self._require_reset()
        return tuple(sid for sid, status in sorted(self._statuses.items()) if status == StageStatus.READY)

    def _next_time(self):
        times = [t for t, _ in self._end_events if t > self._now]
        times += [o.release_time for o in self._orders.values()
                  if o.id not in self._released_orders and o.release_time > self._now]
        return min(times, default=None)

    def _start_error(self, stage_id, alternative_id):
        stage = self._stages.get(stage_id) if isinstance(stage_id, str) else None
        q = self._alternatives.get(alternative_id) if isinstance(alternative_id, str) else None
        if stage is None or q is None or q.stage_id != stage_id:
            return ActionError('ILLEGAL_MODE_COMBO', 'Unknown or mismatched stage/alternative', model_ids=('M02', 'M04'))
        if self._statuses[stage_id] in (StageStatus.RUNNING, StageStatus.COMPLETED):
            return ActionError('STAGE_ALREADY_STARTED', stage_id, model_ids=('M02',))
        if stage.order_id not in self._released_orders:
            return ActionError('ORDER_NOT_RELEASED', stage.order_id, model_ids=('M07',))
        if self._statuses[stage_id] != StageStatus.READY or not all(
                self._statuses[p] == StageStatus.COMPLETED for p in stage.predecessors):
            return ActionError('PREDECESSORS_NOT_COMPLETED', stage_id, model_ids=('M06',))
        if q.factory_id != self._factory:
            return ActionError('CROSS_FACTORY_RESOURCE', stage_id, model_ids=('M03', 'M15'))
        if self._now + q.duration > self._instance.time_upper_bound:
            return ActionError('TIME_BOUND_EXCEEDED', stage_id, model_ids=('M07',))
        conflicts = self._calendars.conflicts(required_resources(stage, q), self._now, self._now + q.duration)
        if conflicts:
            models = {'WORKER': 'M09', 'ROBOT': 'M10', 'STATION': 'M11', 'OBJECT': 'M14'}
            return ActionError('RESOURCE_CONFLICT', 'At least one required resource is occupied',
                               model_ids=tuple(sorted({models[i.resource.kind] for i in conflicts})),
                               details=tuple(asdict(i) for i in conflicts))
        return None

    def get_legal_actions(self):
        self._require_reset()
        if self.terminated:
            return ()
        actions = []
        for sid in self.get_ready_stages():
            for q in self._by_stage[sid]:
                if self._start_error(sid, q.id) is None:
                    actions.append(StartAction(sid, q.id, self._version))
        time = self._next_time()
        if time is not None and time <= self._instance.time_upper_bound:
            actions.append(WaitAction(self._version))
        return tuple(actions)

    def step(self, action):
        self._require_reset()
        if not isinstance(action, (StartAction, WaitAction)):
            raise ActionError('INVALID_ACTION', 'Use StartAction or WaitAction')
        if type(action.state_version) is not int or action.state_version != self._version:
            raise ActionError('STALE_ACTION', 'Refresh actions after every successful transition/reset')
        if self.terminated:
            raise ActionError('EPISODE_FINISHED', 'All stages are actually completed')
        if isinstance(action, WaitAction):
            return self._advance()
        error = self._start_error(action.stage_id, action.alternative_id)
        if error is not None:
            raise error
        q = self._alternatives[action.alternative_id]
        stage = self._stages[action.stage_id]
        keys = required_resources(stage, q)
        end = self._now + q.duration
        self._calendars.try_reserve_all(keys, self._now, end, stage.id)
        self._records[stage.id] = ScheduleRecord(stage.id, q.id, self._now, end)
        heapq.heappush(self._end_events, (end, stage.id))
        self._statuses[stage.id] = StageStatus.RUNNING
        self._version += 1
        self._emit('START', stage.id, q.id, keys=keys)
        return StepResult(self._now, 0, self._version, (stage.id,), terminated=False)

    def _advance(self):
        time = self._next_time()
        if time is None:
            if any(isinstance(a, StartAction) for a in self.get_legal_actions()):
                raise ActionError('WAIT_INVALID', 'No future event; legal START exists')
            time_blocked = any(self._now + q.duration > self._instance.time_upper_bound
                               for sid in self.get_ready_stages() for q in self._by_stage[sid])
            code = 'TIME_BOUND_EXCEEDED' if time_blocked else 'DEADLOCK'
            raise ActionError(code, 'Unfinished with no legal START or future event',
                              details=dict(statuses={s: v.value for s, v in self._statuses.items()},
                                           pending_completions=list(self._end_events)))
        if time > self._instance.time_upper_bound:
            raise ActionError('TIME_BOUND_EXCEEDED', 'Next event is outside the model horizon', model_ids=('M07',))
        completed = tuple(sorted(s for t, s in self._end_events if t == time))
        # Validate the entire completion batch before clock/queue/resource mutation.
        for sid in completed:
            if self._statuses[sid] != StageStatus.RUNNING or self._records[sid].end != time:
                raise ActionError('INVALID_COMPLETION_EVENT', sid)
            self._calendars.check_release(sid, time)
        old_time = self._now
        self._now = time
        self._version += 1
        self._emit('TIME_ADVANCE')
        while self._end_events and self._end_events[0][0] == time:
            heapq.heappop(self._end_events)
        for sid in completed:
            r = self._calendars.release_stage(sid, time)
            self._statuses[sid] = StageStatus.COMPLETED
            self._emit('COMPLETE', sid, self._records[sid].chosen_alternative_id)
            self._emit('RELEASE', sid, keys=r.keys)
        released = self._release_orders()
        self._refresh_ready()
        if self.terminated:
            self._emit('TERMINATED')
        return StepResult(self._now, time - old_time, self._version,
                          completed_ids=completed, released_order_ids=released, terminated=self.terminated)

    def advance_to_next_event(self):
        return self.step(WaitAction(self.state_version))

    def get_schedule(self):
        self._require_reset()
        return Schedule(self._instance.digest, self._assignment,
                        tuple(self._records[s] for s in sorted(self._records)), self.terminated, self._now)

    def get_metrics(self):
        return compute_metrics(self._instance, self.get_schedule())

    def get_trace(self):
        self._require_reset()
        return tuple(self._events)

    def get_resource_occupations(self):
        self._require_reset()
        return self._calendars.get_occupations()

    def snapshot(self):
        self._require_reset()
        return dict(now=self._now, state_version=self._version, instance_digest=self._instance.digest,
                    statuses={s: status.value for s, status in sorted(self._statuses.items())},
                    records=[asdict(self._records[s]) for s in sorted(self._records)],
                    event_queue=sorted(self._end_events), released_orders=sorted(self._released_orders),
                    calendars=self._calendars.snapshot(), events=[asdict(e) for e in self._events],
                    terminated=self.terminated)
