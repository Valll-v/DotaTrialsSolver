"""Предсказательный решатель «Взлома замка».

Не ждёт, пока стрелка окажется в секторе, а считает, **когда она будет в его
центре**, и планирует клик на этот момент минус сквозная задержка. Из этого
следует всё остальное:

- берутся сектора, до которых реактивная схема не успевает в принципе;
- клик приходится в центр, а не туда, где его застало распознавание;
- задержка перестаёт быть пределом и становится поправкой.

Учитывается сужение секторов: ширина считается **на момент прилёта клика**,
а не наблюдения. Сектор живёт около 3.8 с при сужении 7.4°/с, оборот стрелки
занимает 2.8 с — то есть за полоборота цель теряет треть ширины, а узкая до
прилёта может не дожить вовсе.

Промах наказывается блокировкой клика на полсекунды, поэтому стрелять по
сомнительному нельзя: полсекунды при 128°/с — это 64° пути, примерно одна
упущенная цель. Отсюда порог по ширине на прилёте, а не «шанс выше нуля».

Требования: FR-SLV-2..6.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

import numpy as np

from solver.solvers.base import Action
from solver.vision.base import Observation
from solver.vision.lockpick import BLUE, LockpickObservation, Sector

log = logging.getLogger(__name__)

# Скорость сужения сектора, градусов в секунду (замерено на записи: семь
# дорожек дали от -6.8 до -8.5).
SHRINK_DEG_S = 7.4

# Минимальная ширина цели на момент прилёта клика. Ограничивает не тайминг
# (4 мс ошибки перекрываются даже узким сектором), а угловая точность:
# ошибки в центре стрелки и центре сектора по паре градусов каждая.
MIN_WIDTH_ON_ARRIVAL_DEG = 6.0

# Дальше этого не целимся. Планировать на секунду вперёд бессмысленно: за это
# время стрелка успевает развернуться, сектор сузиться, а оценка скорости —
# устареть. На живом прогоне план на 1.3 с снимался почти сразу, и таких
# снятий вышло 324 из 381.
MAX_LEAD_S = 0.6

# Насколько должен сдвинуться план, чтобы стоило его перевыставлять.
REPLAN_MS = 4.0


@dataclass(frozen=True, slots=True)
class Plan:
    """Куда и когда целимся."""

    sector: Sector
    arrival: float      # когда стрелка будет в центре сектора
    fire_at: float      # когда нажимать: arrival - задержка
    width_on_arrival: float
    direction: float    # знак скорости на момент планирования
    speed: float        # сама скорость: её смена делает расчёт неверным


class LockpickPredictiveSolver:
    """Целится в центр сектора с упреждением на сквозную задержку."""

    def __init__(
        self,
        *,
        latency_s: float,
        history: int = 10,
        min_samples: int = 3,
        cooldown_s: float = 0.25,
        prefer_blue: bool = True,
        max_lead_s: float = MAX_LEAD_S,
        min_width_deg: float = MIN_WIDTH_ON_ARRIVAL_DEG,
        shrink_deg_s: float = SHRINK_DEG_S,
        replan_ms: float = REPLAN_MS,
    ) -> None:
        self.latency_s = latency_s
        self.min_samples = min_samples
        self.cooldown_s = cooldown_s
        self.prefer_blue = prefer_blue
        self.max_lead_s = max_lead_s
        self.min_width_deg = min_width_deg
        self.shrink_deg_s = shrink_deg_s
        self.replan_s = replan_ms / 1000.0

        self._history: deque[tuple[float, float]] = deque(maxlen=history)
        self._plan: Plan | None = None
        self._last_fire_t: float | None = None
        self.planned = 0
        self.dropped = 0
        self.skipped_too_narrow = 0
        self.skipped_unreachable = 0
        # Допуск на сдвиг прогноза, при котором план ещё считается верным.
        # Мельче — начинается шторм перевыставлений, крупнее — клик уедет.
        self.tolerance_s = 0.025

    def reset(self) -> None:
        self._history.clear()
        self._plan = None
        self._last_fire_t = None

    # --- динамика ---------------------------------------------------------

    @property
    def speed_deg_s(self) -> float | None:
        """Угловая скорость по МНК на развёрнутых углах.

        Развёртка обязательна: без неё переход через ноль выглядит скачком
        на 350°, и оценка разлетается.
        """
        if len(self._history) < self.min_samples:
            return None
        times = np.array([t for t, _ in self._history])
        angles = np.unwrap(np.deg2rad([a for _, a in self._history]))
        if times[-1] - times[0] <= 0:
            return None
        slope = np.polyfit(times - times[0], np.rad2deg(angles), 1)[0]
        return float(slope)

    def _note(self, observation: LockpickObservation) -> None:
        """Запомнить наблюдение, оборвав историю на развороте.

        После попадания стрелка меняет направление; смешивать точки до и
        после в одной регрессии — значит получить скорость около нуля.
        """
        if self._history:
            previous_t, previous_a = self._history[-1]
            step = (observation.needle - previous_a + 180.0) % 360.0 - 180.0
            speed = self.speed_deg_s
            if speed is not None and step != 0 and np.sign(step) != np.sign(speed):
                self._history.clear()
        self._history.append((observation.t, observation.needle))

    # --- планирование -----------------------------------------------------

    def _time_to(self, needle: float, target: float, speed: float) -> float:
        """Сколько секунд стрелке до угла target при текущем направлении."""
        if speed > 0:
            delta = (target - needle) % 360.0
        else:
            delta = (needle - target) % 360.0
        return delta / abs(speed)

    def _candidates(self, observation: LockpickObservation, speed: float) -> list[Plan]:
        plans = []
        for sector in observation.sectors:
            lead = self._time_to(observation.needle, sector.angle, speed)
            if lead > self.max_lead_s:
                self.skipped_unreachable += 1
                continue
            # Ширина на момент прилёта, а не наблюдения: за полоборота цель
            # теряет треть ширины, а узкая может не дожить вовсе.
            width = sector.width - self.shrink_deg_s * lead
            if width < self.min_width_deg:
                self.skipped_too_narrow += 1
                continue
            arrival = observation.t + lead
            plans.append(
                Plan(
                    sector=sector,
                    arrival=arrival,
                    fire_at=arrival - self.latency_s,
                    width_on_arrival=width,
                    direction=float(np.sign(speed)),
                    speed=float(speed),
                )
            )
        return plans

    def _choose(self, plans: list[Plan]) -> Plan | None:
        """Синие вперёд: они продлевают партию, а время здесь — всё.

        Среди равных берём ближайший по времени: чем дольше ждём, тому
        больше шансов, что прогноз устареет.
        """
        if not plans:
            return None
        plans.sort(key=lambda p: (p.sector.kind != BLUE if self.prefer_blue else False, p.arrival))
        return plans[0]

    def on_observation(self, observation: Observation | None) -> Action | None:
        if not isinstance(observation, LockpickObservation):
            # Стрелку потеряли — а именно это и происходит после промаха.
            # Оставить план взведённым значит выстрелить вслепую: он
            # рассчитан по обстановке, которой мы больше не видим.
            if self._plan is not None:
                self._plan = None
                self.dropped += 1
                return Action(at=0.0, kind="cancel", reason="стрелка потеряна")
            return None

        self._note(observation)

        # Остывание отсчитывается ОТ срабатывания, а не от планирования:
        # момент клика лежит в будущем, и наивное сравнение блокировало бы
        # перепланирование с самой постановки плана — цель успела бы смениться,
        # а солвер об этом не узнал.
        if self._last_fire_t is not None and 0.0 <= observation.t - self._last_fire_t < self.cooldown_s:
            return None

        speed = self.speed_deg_s
        if speed is None or abs(speed) < 1.0:
            return None

        # План уже стоит и ещё не отработал — трогаем его только если он
        # перестал быть верным. Иначе получается шторм перевыставлений: на
        # живом прогоне вышел 391 план за партию, и каждый превращался в
        # отдельный клик.
        if self._plan is not None and observation.t < self._plan.fire_at:
            if self._still_valid(observation, speed):
                return None
            self._plan = None
            self.dropped += 1
            return Action(at=observation.t, kind="cancel", reason="план устарел")

        best = self._choose(self._candidates(observation, speed))
        if best is None:
            return None

        # Клик уже не успеть: момент нажатия в прошлом.
        if best.fire_at <= observation.t:
            return None

        self.planned += 1
        self._plan = best
        self._last_fire_t = best.fire_at
        return Action(
            at=best.fire_at,
            kind="click",
            button="left",
            reason=(
                f"{best.sector.kind} сектор {best.sector.angle:.1f}°, "
                f"прилёт через {(best.arrival - observation.t) * 1000:.0f} мс, "
                f"ширина к тому моменту {best.width_on_arrival:.1f}°"
            ),
            detail={
                "needle": round(observation.needle, 2),
                "sector": round(best.sector.angle, 2),
                "kind": best.sector.kind,
                "width_now": round(best.sector.width, 2),
                "width_on_arrival": round(best.width_on_arrival, 2),
                "speed": round(speed, 1),
                "arrival": best.arrival,
                "lead_ms": round((best.arrival - observation.t) * 1000, 1),
            },
        )

    def _still_valid(self, observation: LockpickObservation, speed: float) -> bool:
        """Остаётся ли поставленный план верным.

        Проверяем три вещи: цель на месте, направление не изменилось, и
        пересчитанный момент прилёта не уехал. Всё остальное — мелкие
        поправки, ради которых снимать и ставить план заново не стоит.
        """
        plan = self._plan
        assert plan is not None

        # Развернуло — весь расчёт недействителен.
        if np.sign(speed) != plan.direction:
            return False

        # Темп изменился — а после промаха игра как раз замедляет стрелку.
        # План считался по прежней скорости и теперь ведёт мимо.
        #
        # Порог широкий намеренно: оценка скорости шумит (распознавание 79%,
        # интервалы между кадрами неровные), и при 25% планы снимались на
        # ровном месте — 97 из 124 за прогон, по одной и той же цели подряд.
        # Ловить надо настоящее замедление, а не дрожание оценки.
        if abs(abs(speed) - abs(plan.speed)) > 0.45 * abs(plan.speed):
            return False

        target = next(
            (
                s for s in observation.sectors
                if s.kind == plan.sector.kind
                and abs((s.angle - plan.sector.angle + 180) % 360 - 180) < 6.0
            ),
            None,
        )
        if target is None:
            return False   # сектор исчез или был взят

        arrival = observation.t + self._time_to(observation.needle, target.angle, speed)
        return abs(arrival - plan.arrival) < self.tolerance_s

    def summary(self) -> str:
        return (
            f"планов {self.planned}, снято устаревших {self.dropped}, "
            f"пропущено: узких {self.skipped_too_narrow}, далёких {self.skipped_unreachable}"
        )
