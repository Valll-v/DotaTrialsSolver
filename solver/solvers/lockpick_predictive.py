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

# Цель обязана быть неподвижной. Сектора в игре стоят на месте до самого
# исчезновения; всё, что «сектором» движется, — не цель, а артефакт: синее
# свечение самой стрелки (едет вместе с ней и на разборе двух боевых
# прогонов дало ВСЕ до единого промахи по «синим») или искры от попадания.
#
# Проверяем не «сколько секунд назад», а «насколько с тех пор уехала
# стрелка»: артефакт движется ВМЕСТЕ с ней, поэтому мерить надо её путём.
# Фиксированное окно по времени этого не умеет — при штрафном замедлении
# (замерено 16-54°/с против обычных 128) свечение за 0.06 с смещается на
# 1.2°, укладывается в допуск и снова становится «целью». Ровно так и
# выглядел шторм кликов в пустоту после промаха.
#
# Порог пути выбран вчетверо больше допуска: пока стрелка не ушла на 12°,
# сказать о кандидате нечего.
NEEDLE_TRAVEL_DEG = 12.0
STATIC_TOLERANCE_DEG = 2.5
# Насколько далеко в прошлое смотреть. Больше секунды бессмысленно: сектор
# живёт около 3.8 с и за это время успевает заметно сузиться.
STATIC_MEMORY_S = 1.2

# Насколько близко стрелка должна подойти к цели, чтобы её исчезновение
# перестало что-либо значить. Стрелка и синие сектора одного цвета и одного
# уровня яркости, поэтому подходящая стрелка закрывает цель собой: замерено,
# что синий сектор виден лишь на 53% кадров, когда стрелка ближе 12°, против
# 94% вдали. Снимать план по такому исчезновению — значит отменять выстрел
# ровно в последние 100 мс перед прилётом, уже прицелившись.
OCCLUSION_DEG = 15.0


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
        # История секторов для проверки статичности. Хранится дольше окна
        # STATIC_AGE_S с запасом; чистится по времени в _note.
        self._sector_history: deque[tuple[float, tuple[Sector, ...]]] = deque()
        self._plan: Plan | None = None
        self._last_fire_t: float | None = None
        self.planned = 0
        self.dropped = 0
        self.skipped_too_narrow = 0
        self.skipped_unreachable = 0
        self.skipped_moving = 0
        # Допуск на сдвиг прогноза, при котором план ещё считается верным:
        # нижняя граница плюс доля от упреждения. Мельче — шторм
        # перевыставлений, крупнее — клик уедет мимо.
        self.tolerance_s = 0.025
        self.tolerance_fraction = 0.10

    def reset(self) -> None:
        self._history.clear()
        self._sector_history.clear()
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
        # Историю секторов на развороте НЕ чистим: сектора статичны и их
        # прошлое остаётся верным независимо от манёвров стрелки.
        self._sector_history.append((observation.t, observation.needle, observation.sectors))
        horizon = observation.t - STATIC_MEMORY_S
        while self._sector_history and self._sector_history[0][0] < horizon:
            self._sector_history.popleft()

    def _is_static(self, sector: Sector, now: float, needle: float) -> bool:
        """Стоял ли сектор на месте, пока стрелка уходила от него."""
        for t, then, sectors in self._sector_history:
            if abs((needle - then + 180.0) % 360.0 - 180.0) < NEEDLE_TRAVEL_DEG:
                continue   # стрелка с тех пор почти не сдвинулась — не судим
            for old in sectors:
                if old.kind != sector.kind:
                    continue
                delta = abs((old.angle - sector.angle + 180.0) % 360.0 - 180.0)
                if delta <= STATIC_TOLERANCE_DEG:
                    return True
        return False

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
            if not self._is_static(sector, observation.t, observation.needle):
                self.skipped_moving += 1
                continue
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
            # Стрелка уже накрыла цель — её отсутствие в кадре не новость,
            # а тень от самой стрелки. План оставляем как есть: он рассчитан
            # по обстановке, которая с тех пор не менялась.
            occluded = abs(
                (observation.needle - plan.sector.angle + 180.0) % 360.0 - 180.0
            ) < OCCLUSION_DEG
            return occluded   # иначе сектор исчез или был взят

        arrival = observation.t + self._time_to(observation.needle, target.angle, speed)

        # Допуск растёт вместе с упреждением. Абсолютные 25 мс убивали любой
        # дальний план: при прилёте через 584 мс ошибка оценки скорости всего
        # в 5% сдвигает расчёт на 29 мс, и план снимался, хотя цель, угол и
        # абсолютный момент прилёта не менялись — в логе это выглядело как
        # три подряд «план снят» по одному и тому же сектору 329.7°.
        lead = max(plan.arrival - observation.t, 0.0)
        tolerance = max(self.tolerance_s, lead * self.tolerance_fraction)
        return abs(arrival - plan.arrival) < tolerance

    def summary(self) -> str:
        return (
            f"планов {self.planned}, снято устаревших {self.dropped}, "
            f"пропущено: узких {self.skipped_too_narrow}, далёких {self.skipped_unreachable}, "
            f"подвижных {self.skipped_moving}"
        )
