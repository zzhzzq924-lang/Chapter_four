"""Immutable execution/trace interchange; not an independent validator."""

from dataclasses import asdict, dataclass
from enum import Enum

from .instance import FactoryAssignment


class StageStatus(str, Enum):
    NOT_READY = 'NOT_READY'
    READY = 'READY'
    RUNNING = 'RUNNING'
    COMPLETED = 'COMPLETED'


@dataclass(frozen=True, order=True, slots=True)
class ResourceKey:
    kind: str  # WORKER / ROBOT / STATION / OBJECT
    id: str


@dataclass(frozen=True, slots=True)
class ScheduleRecord:
    stage_id: str
    chosen_alternative_id: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class ResourceOccupation:
    resource: ResourceKey
    stage_id: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class EventRecord:
    event_id: int
    time: int
    state_version: int
    kind: str
    stage_id: str | None = None
    alternative_id: str | None = None
    order_id: str | None = None
    resource_keys: tuple[ResourceKey, ...] = ()


@dataclass(frozen=True, slots=True)
class Schedule:
    instance_digest: str
    assignments: FactoryAssignment
    records: tuple[ScheduleRecord, ...]
    complete: bool
    observed_time: int

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StepResult:
    now: int
    dt: int
    state_version: int
    started_ids: tuple[str, ...] = ()
    completed_ids: tuple[str, ...] = ()
    released_order_ids: tuple[str, ...] = ()
    terminated: bool = False


@dataclass(frozen=True, slots=True)
class Metrics:
    complete: bool
    Cmax: int | None
    order_completion: tuple[tuple[str, int], ...]
    W_HR: int | None
    U_H: float | None
    U_R: float | None
    notes: tuple[str, ...] = ()
    independent_validation: bool = False

    def to_dict(self):
        return asdict(self)
