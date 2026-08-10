"""Интерфейс решателя.

Солвер получает поток наблюдений и решает, что и когда нажать. Вся история
живёт здесь: детектор состояния не имеет (FR-VIS-6), поэтому оценка
динамики — забота солвера.

Требования: FR-SLV-1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from solver.vision.base import Observation


@dataclass(frozen=True, slots=True)
class Action:
    """Что нажать и когда, по шкале perf_counter.

    reason заполняется всегда: без него промах не разобрать, а разбираемость
    промахов — требование PRD Р5.
    """

    at: float
    kind: str = "click"
    button: str = "left"
    key: str = ""
    reason: str = ""
    detail: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Solver(Protocol):
    """Превращает наблюдения в действия."""

    def on_observation(self, observation: Observation | None) -> Action | None:
        """Решение по очередному наблюдению. None — ничего не делать."""

    def reset(self) -> None:
        """Забыть историю: началась новая партия."""
