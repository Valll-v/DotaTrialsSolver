"""Реактивный решатель «Взлома замка»: стрелка в секторе — клик.

Это **инструмент отладки**, а не конечный алгоритм. Он прогоняет всю цепочку
вживую — захват, детектор, решение, ввод, аварийная остановка — и даёт
базовый счёт, с которым потом сравнивать настоящий планировщик.

Ему намеренно не нужны ни выбор цели, ни горизонт планирования: он берёт
первое, во что попадает. Человек так не играет (попадание разворачивает
стрелку, и выбор цели определяет всё дальнейшее — см.
docs/minigames/lockpick.md), поэтому обгонять человека он не должен и не
будет. Его задача — доказать, что цепочка работает.

Единственная уступка точности: перед кликом проверяется, что за время
сквозной задержки стрелка не успеет выйти из сектора. Окно попадания
156–218 мс против задержки 32 мс, так что уступка дешёвая, а без неё
попадания у дальнего края превращались бы в промахи.
"""

from __future__ import annotations

import logging
from collections import deque

from solver.solvers.base import Action
from solver.vision.base import Observation
from solver.vision.lockpick import BLUE, LockpickObservation, Sector

log = logging.getLogger(__name__)

# Столько ждём после клика, прежде чем рассматривать следующий: попадание
# разворачивает стрелку и гасит сектор, и всё это не мгновенно.
COOLDOWN_S = 0.30

# Запас у края сектора, чтобы не целиться в самую кромку.
EDGE_MARGIN_DEG = 1.5


class LockpickReactiveSolver:
    """Кликает, как только стрелка оказалась внутри сектора."""

    def __init__(
        self,
        *,
        latency_s: float,
        cooldown_s: float = COOLDOWN_S,
        edge_margin_deg: float = EDGE_MARGIN_DEG,
        prefer_blue: bool = True,
        history: int = 6,
    ) -> None:
        self.latency_s = latency_s
        self.cooldown_s = cooldown_s
        self.edge_margin_deg = edge_margin_deg
        self.prefer_blue = prefer_blue
        self._history: deque[tuple[float, float]] = deque(maxlen=history)
        self._last_click_t: float | None = None
        self.clicks = 0
        self.skipped_cooldown = 0
        self.skipped_would_exit = 0

    def reset(self) -> None:
        self._history.clear()
        self._last_click_t = None

    # --- оценка движения --------------------------------------------------

    @property
    def speed_deg_s(self) -> float | None:
        """Угловая скорость по последним наблюдениям, со знаком направления."""
        if len(self._history) < 2:
            return None
        (t0, a0), (t1, a1) = self._history[0], self._history[-1]
        if t1 <= t0:
            return None
        delta = (a1 - a0 + 180.0) % 360.0 - 180.0
        return delta / (t1 - t0)

    def _predict(self, angle: float, seconds: float) -> float | None:
        speed = self.speed_deg_s
        if speed is None:
            return None
        return (angle + speed * seconds) % 360.0

    # --- решение ----------------------------------------------------------

    def on_observation(self, observation: Observation | None) -> Action | None:
        if not isinstance(observation, LockpickObservation):
            # Кадр не распознан — обычно это эпизод, где стрелки нет вовсе.
            # История при этом не чистится: движение продолжится тем же.
            return None

        self._history.append((observation.t, observation.needle))

        if self._last_click_t is not None and observation.t - self._last_click_t < self.cooldown_s:
            self.skipped_cooldown += 1
            return None

        target = self._target(observation)
        if target is None:
            return None

        # Клик долетит через latency_s. Если к тому моменту стрелка уже
        # выйдет из сектора, нажимать незачем.
        arrival = self._predict(observation.needle, self.latency_s)
        if arrival is not None and not target.contains(arrival, margin=-self.edge_margin_deg):
            self.skipped_would_exit += 1
            return None

        self._last_click_t = observation.t
        self.clicks += 1
        return Action(
            at=observation.t,
            kind="click",
            button="left",
            reason=f"стрелка {observation.needle:.1f}° в {target.kind} секторе {target.angle:.1f}°",
            detail={
                "needle": round(observation.needle, 2),
                "sector": round(target.angle, 2),
                "kind": target.kind,
                "width": round(target.width, 2),
                "speed": round(self.speed_deg_s or 0.0, 1),
            },
        )

    def _target(self, observation: LockpickObservation) -> Sector | None:
        """Сектор под стрелкой. Синий предпочтительнее: он продлевает партию."""
        hits = [s for s in observation.sectors if s.contains(observation.needle)]
        if not hits:
            return None
        if self.prefer_blue:
            hits.sort(key=lambda s: (s.kind != BLUE, -s.width))
        return hits[0]

    def summary(self) -> str:
        return (
            f"кликов {self.clicks}, пропущено: остывание {self.skipped_cooldown}, "
            f"не успел бы {self.skipped_would_exit}"
        )
