"""Half-open interval calendars with all-or-nothing multi-resource commits."""

from dataclasses import asdict, dataclass

from model.records import ResourceKey, ResourceOccupation
from .actions import ActionError


@dataclass(frozen=True, slots=True)
class Reservation:
    stage_id: str
    start: int
    end: int
    keys: tuple[ResourceKey, ...]


def required_resources(stage, alternative):
    keys = [ResourceKey('STATION', alternative.station_id)]
    if alternative.worker_id is not None:
        keys.append(ResourceKey('WORKER', alternative.worker_id))
    if alternative.robot_id is not None:
        keys.append(ResourceKey('ROBOT', alternative.robot_id))
    keys.extend(ResourceKey('OBJECT', b) for b in stage.object_ids)
    return tuple(sorted(keys))


class ResourceCalendars:
    def __init__(self, keys):
        keys = tuple(keys)
        if any(not isinstance(k, ResourceKey) or k.kind not in
                ('WORKER', 'ROBOT', 'STATION', 'OBJECT') or not isinstance(k.id, str) or not k.id for k in keys) or len(set(keys)) != len(keys):
            raise ActionError('INVALID_RESOURCE_KEYS', 'Registered typed resource keys must be unique')
        self._intervals = {k: [] for k in sorted(keys)}
        self._reservations = {}
        self._active = set()
        self._revision = 0

    def _check(self, keys, start, end):
        keys = tuple(keys)
        if not keys or any(not isinstance(k, ResourceKey) or not isinstance(k.kind, str)
                           or not isinstance(k.id, str) for k in keys):
            raise ActionError('INVALID_RESOURCE_KEYS', 'Typed resource keys required')
        if len(set(keys)) != len(keys) or any(k not in self._intervals for k in keys):
            raise ActionError('INVALID_RESOURCE_KEYS', 'Unknown, duplicate or empty resource keys')
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ActionError('INVALID_INTERVAL', 'Require integer 0 <= start < end')
        return tuple(sorted(keys))

    def conflicts(self, keys, start, end):
        keys = self._check(keys, start, end)
        return tuple(i for k in keys for i in self._intervals[k]
                     if max(start, i.start) < min(end, i.end))

    def first_common_window(self, keys, earliest, duration, horizon):
        if type(earliest) is not int or earliest < 0 or type(duration) is not int or duration <= 0 or type(horizon) is not int or horizon < 0:
            raise ActionError('INVALID_INTERVAL', 'Positive duration and nonnegative integer horizon required')
        keys = self._check(keys, earliest, earliest + duration)
        time = earliest
        while time + duration <= horizon:
            conflicts = self.conflicts(keys, time, time + duration)
            if not conflicts:
                return time
            time = max(i.end for i in conflicts)
        return None

    def try_reserve_all(self, keys, start, end, stage_id):
        keys = self._check(keys, start, end)
        if not isinstance(stage_id, str) or not stage_id or stage_id in self._reservations:
            raise ActionError('DUPLICATE_RESERVATION', 'Stage reservation ID must be new')
        conflicts = self.conflicts(keys, start, end)
        if conflicts:
            models = {'WORKER': 'M09', 'ROBOT': 'M10', 'STATION': 'M11', 'OBJECT': 'M14'}
            raise ActionError('RESOURCE_CONFLICT', 'Joint reservation rejected before any mutation',
                              model_ids=tuple(sorted({models[i.resource.kind] for i in conflicts})),
                              details=tuple(asdict(i) for i in conflicts))
        # All validation occurs before committing any calendar or active lock.
        reservation = Reservation(stage_id, start, end, keys)
        for k in keys:
            self._intervals[k].append(ResourceOccupation(k, stage_id, start, end))
            self._intervals[k].sort(key=lambda i: (i.start, i.end, i.stage_id))
        self._reservations[stage_id] = reservation
        self._active.add(stage_id)
        self._revision += 1
        return reservation

    def check_release(self, stage_id, time):
        r = self._reservations.get(stage_id)
        if r is None or stage_id not in self._active:
            raise ActionError('INVALID_RELEASE', 'No active reservation for this stage', model_ids=('M13',))
        if type(time) is not int or time != r.end:
            raise ActionError('RESOURCE_RELEASE_VIOLATION', 'All participants release exactly at stage end', model_ids=('M13',))
        return r

    def release_stage(self, stage_id, time):
        r = self.check_release(stage_id, time)
        self._active.remove(stage_id)
        self._revision += 1
        return r

    def get_occupations(self):
        return tuple(i for k in sorted(self._intervals) for i in self._intervals[k])

    def active_reservations(self):
        return tuple(self._reservations[s] for s in sorted(self._active))

    def snapshot(self):
        return dict(revision=self._revision,
                    occupations=[asdict(i) for i in self.get_occupations()],
                    active=[asdict(r) for r in self.active_reservations()])
