"""Abstract heterogeneous resources; all IDs are global within an instance."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Factory:
    id: str
    worker_ids: tuple[str, ...] = ()
    robot_ids: tuple[str, ...] = ()
    station_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Worker:
    id: str
    factory_id: str
    capability_tags: tuple[str, ...]
    eligible_station_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Robot:
    id: str
    factory_id: str
    capability_tags: tuple[str, ...]
    eligible_station_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Station:
    id: str
    factory_id: str
    capability_tags: tuple[str, ...]
    capacity: int = 1
