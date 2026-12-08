"""One atomic stage/alternative action, or explicit event-advancing WAIT."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StartAction:
    stage_id: str
    alternative_id: str
    state_version: int


@dataclass(frozen=True, slots=True)
class WaitAction:
    state_version: int


class ActionError(ValueError):
    def __init__(self, code, message, *, model_ids=(), details=None):
        self.code = code
        self.model_ids = tuple(model_ids)
        self.details = details
        super().__init__(f'{code}: {message}')
