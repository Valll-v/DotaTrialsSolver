"""Тесты предсказательного решателя (T-17).

Наблюдения собираются вручную: проверяется расчёт момента и выбор цели,
а не распознавание.
"""

from __future__ import annotations

import numpy as np
import pytest

from solver.solvers.base import Solver
from solver.solvers.lockpick_predictive import (
    NEEDLE_TRAVEL_DEG,
    LockpickPredictiveSolver,
)
from solver.vision.lockpick import BLUE, GOLD, LockpickObservation, Sector

LATENCY = 0.032
SPEED = 128.5   # градусов в секунду, как на записи


def sector(angle: float, width: float = 24.0, kind: str = GOLD) -> Sector:
    return Sector(angle=angle, width=width, kind=kind)


def look(t: float, needle: float, *sectors: Sector) -> LockpickObservation:
    return LockpickObservation(t=t, confidence=1.0, values={}, needle=needle, sectors=tuple(sectors))


def make(**kwargs) -> LockpickPredictiveSolver:
    kwargs.setdefault("latency_s", LATENCY)
    return LockpickPredictiveSolver(**kwargs)


def sweep(solver, start: float, *sectors: Sector, speed: float = SPEED, steps: int = 5,
          t0: float = 0.0, dt: float = 0.015):
    """Прогнать несколько кадров равномерного вращения.

    Секторная история засевается наблюдением на 0.3 с раньше начала:
    проверка статичности требует, чтобы цель уже была видна в прошлом, а
    короткому свипу этой истории взять неоткуда. Засев напрямую, а не через
    on_observation — у того есть побочные эффекты (снятие планов, история
    скорости), которые исказили бы проверяемый сценарий. Стрелка в засеве
    стоит там, где она была бы 0.3 с назад: проверка сравнивает именно её
    пройденный путь.
    """
    if sectors:
        solver._sector_history.appendleft(
            (t0 - 0.3, (start - speed * 0.3) % 360.0, tuple(sectors))
        )
    actions = []
    for i in range(steps):
        angle = (start + speed * dt * i) % 360.0
        actions.append(solver.on_observation(look(t0 + dt * i, angle, *sectors)))
    return [a for a in actions if a is not None]


class TestSpeed:
    def test_needs_several_samples(self):
        solver = make(min_samples=3)
        solver.on_observation(look(0.0, 10.0))
        solver.on_observation(look(0.015, 12.0))
        assert solver.speed_deg_s is None

    def test_estimates_speed_by_least_squares(self):
        solver = make()
        sweep(solver, 10.0, steps=6)
        assert solver.speed_deg_s == pytest.approx(SPEED, rel=0.05)

    def test_survives_wraparound(self):
        """Без развёртки переход через ноль выглядит скачком на 350°."""
        solver = make()
        sweep(solver, 350.0, steps=6)
        assert solver.speed_deg_s == pytest.approx(SPEED, rel=0.05)

    def test_reversal_clears_history(self):
        """После попадания стрелка идёт обратно. Смешать точки до и после
        в одной регрессии — получить скорость около нуля.
        """
        solver = make()
        sweep(solver, 10.0, steps=5)
        assert solver.speed_deg_s > 0
        for i in range(5):
            solver.on_observation(look(0.1 + 0.015 * i, 80.0 - SPEED * 0.015 * i))
        assert solver.speed_deg_s < 0


class TestAiming:
    def test_fires_before_arrival_by_the_latency(self):
        """Суть упреждения: клик уходит раньше на сквозную задержку."""
        solver = make()
        actions = sweep(solver, 0.0, sector(60.0), steps=4)
        assert actions
        action = actions[0]
        assert action.at == pytest.approx(action.detail["arrival"] - LATENCY, abs=1e-6)

    def test_aims_at_the_centre_not_the_edge(self):
        """FR-SLV-4: центр даёт симметричный запас по обе стороны."""
        solver = make()
        actions = sweep(solver, 0.0, sector(60.0, width=30.0), steps=4)
        assert actions
        assert actions[0].detail["sector"] == pytest.approx(60.0)

    def test_takes_a_narrow_sector(self):
        """Узкая цель берётся, если к прилёту останется достаточно ширины.

        8.5° за 0.44 с пути потеряет 3.2° и придёт к 5.3° — при пороге 4°
        это допустимо, при 6° уже нет. Порог задаёт угловая точность, а не
        задержка: 4 мс временной ошибки перекрываются и узким сектором.
        """
        solver = make(min_width_deg=4.0)
        actions = sweep(solver, 0.0, sector(60.0, width=8.5), steps=4)
        assert actions, "узкая цель упущена"
        assert actions[0].detail["width_on_arrival"] < 6.0

    def test_ignores_targets_behind_the_needle(self):
        """Цель позади — это почти полный оборот, а не «рядом»."""
        solver = make(max_lead_s=0.5)
        actions = sweep(solver, 100.0, sector(60.0), steps=4)
        assert not actions
        assert solver.skipped_unreachable > 0

    def test_direction_is_respected(self):
        """При обратном вращении ближней становится другая цель."""
        solver = make()
        actions = sweep(solver, 100.0, sector(60.0), speed=-SPEED, steps=4)
        assert actions
        assert actions[0].detail["sector"] == pytest.approx(60.0)


class TestShrinking:
    def test_width_is_computed_at_arrival_not_now(self):
        """Сектор сужается на 7.4°/с: за полоборота теряет треть ширины."""
        solver = make()
        actions = sweep(solver, 0.0, sector(70.0, width=20.0), steps=4)
        assert actions
        detail = actions[0].detail
        assert detail["width_on_arrival"] < detail["width_now"]

    def test_target_that_will_vanish_is_skipped(self):
        """Узкая и далёкая цель до прилёта не доживёт — стрелять по ней
        значит поймать полсекунды блокировки за промах.
        """
        solver = make(min_width_deg=6.0, max_lead_s=3.0)
        # 8° на расстоянии почти полного оборота: за 2.7 с потеряет 20°.
        actions = sweep(solver, 10.0, sector(0.0, width=8.0), steps=4)
        assert not actions
        assert solver.skipped_too_narrow > 0

    def test_wide_far_target_survives(self):
        solver = make(min_width_deg=6.0, max_lead_s=2.5)
        actions = sweep(solver, 10.0, sector(300.0, width=28.0), steps=4)
        assert actions


class TestTargetChoice:
    def test_prefers_blue(self):
        """Синие продлевают партию: время — единственный расходуемый ресурс."""
        solver = make()
        actions = sweep(solver, 0.0, sector(60.0, 24.0, GOLD), sector(70.0, 24.0, BLUE), steps=4)
        assert actions
        assert actions[0].detail["kind"] == BLUE

    def test_takes_gold_when_no_blue_reachable(self):
        solver = make(max_lead_s=0.8)
        actions = sweep(solver, 0.0, sector(60.0, 24.0, GOLD), sector(300.0, 24.0, BLUE), steps=4)
        assert actions
        assert actions[0].detail["kind"] == GOLD

    def test_nearest_among_equals(self):
        solver = make()
        actions = sweep(solver, 0.0, sector(60.0, 24.0, GOLD), sector(70.0, 24.0, GOLD), steps=4)
        assert actions
        assert actions[0].detail["sector"] == pytest.approx(60.0)


class TestReplanning:
    def test_does_not_repeat_the_same_plan(self):
        """Иначе план перевыставлялся бы на каждом кадре — сотни раз в секунду."""
        solver = make()
        actions = sweep(solver, 0.0, sector(70.0), steps=10)
        assert len(actions) == 1

    def test_replans_when_the_target_changes(self):
        """Смена цели проходит в два шага: сперва снять устаревший план,
        потом поставить новый. Так отмена доходит до планировщика сразу,
        даже если замены ещё нет.
        """
        solver = make(cooldown_s=0.0)
        assert sweep(solver, 0.0, sector(70.0, 24.0, GOLD), steps=4)
        actions = sweep(solver, 60.0, sector(150.0, 24.0, GOLD), sector(90.0, 24.0, BLUE),
                        steps=6, t0=0.2)
        kinds = [a.kind for a in actions]
        assert "cancel" in kinds, "устаревший план не снят"
        plans = [a for a in actions if a.kind == "click"]
        assert plans and plans[0].detail["kind"] == BLUE

    def test_cooldown_starts_at_the_shot_not_at_the_plan(self):
        """Момент клика лежит в будущем. Отсчитывать остывание от постановки
        плана — значит запретить перепланирование ровно тогда, когда оно
        нужнее всего: цель ещё может смениться.
        """
        solver = make(cooldown_s=0.3)
        actions = sweep(solver, 0.0, sector(60.0), steps=4)
        assert actions
        fire_at = actions[0].at

        # Сразу после выстрела — заблокировано остыванием.
        assert not sweep(solver, 70.0, sector(200.0), steps=4, t0=fire_at + 0.05)

    def test_replanning_is_allowed_before_the_shot(self):
        """До выстрела цель ещё может смениться, и это надо замечать."""
        solver = make(cooldown_s=0.3)
        actions = sweep(solver, 0.0, sector(60.0), steps=4)
        assert actions
        # Цель исчезла — план обязан сняться, хотя выстрел ещё не был.
        cancel = solver.on_observation(look(0.060, 7.7))
        assert cancel is not None and cancel.kind == "cancel"


class TestStaticFilter:
    """Цель обязана быть неподвижной (см. STATIC_AGE_S в солвере).

    На двух боевых прогонах все промахи по «синим» до единого оказались
    кликами по свечению самой стрелки или искрам попадания — подвижным
    артефактам, которые детектор выдаёт за сектора.
    """

    def test_sector_moving_with_the_needle_is_not_a_target(self):
        """Свечение стрелки: «сектор» в паре градусов впереди на каждом кадре."""
        solver = make()
        clicks = []
        for i in range(30):
            t = 0.015 * i
            needle = (SPEED * 0.015 * i) % 360.0
            glow = sector((needle + 4.0) % 360.0, 12.0, BLUE)
            action = solver.on_observation(look(t, needle, glow))
            if action is not None and action.kind == "click":
                clicks.append(action)
        assert not clicks, "свечение стрелки принято за цель"
        assert solver.skipped_moving > 0

    def test_fresh_sector_becomes_a_target_once_it_proves_static(self):
        """Новый сектор без истории пропускается, но не навсегда."""
        solver = make()
        clicks = []
        for i in range(30):
            t = 0.015 * i
            needle = (SPEED * 0.015 * i) % 360.0
            action = solver.on_observation(look(t, needle, sector(80.0, 24.0, GOLD)))
            if action is not None and action.kind == "click":
                clicks.append((t, action))
        assert clicks, "статичная цель так и не взята"
        # Пока стрелка не отъехала на NEEDLE_TRAVEL_DEG, сказать о цели
        # нечего: неподвижна она или едет вместе со стрелкой — неотличимо.
        assert clicks[0][0] >= NEEDLE_TRAVEL_DEG / SPEED

    def test_glow_is_rejected_even_when_the_needle_crawls(self):
        """Штраф замедляет стрелку — проверка обязана это пережить.

        При 20°/с свечение за 0.06 с смещается на 1.2° и уложилось бы в
        допуск любого короткого окна по времени. Критерий по пути стрелки
        от скорости не зависит, поэтому ждёт столько, сколько нужно.
        """
        solver = make()
        slow = 20.0
        clicks = []
        for i in range(120):
            t = 0.015 * i
            needle = (slow * t) % 360.0
            glow = sector((needle + 4.0) % 360.0, 12.0, BLUE)
            action = solver.on_observation(look(t, needle, glow))
            if action is not None and action.kind == "click":
                clicks.append(action)
        assert not clicks, "свечение принято за цель на медленной стрелке"

    def test_drifting_sparks_are_not_a_target(self):
        """Искры попадания дрейфуют по кольцу и мерцают."""
        solver = make()
        clicks = []
        for i in range(30):
            t = 0.015 * i
            needle = (SPEED * 0.015 * i) % 360.0
            sparks = sector((200.0 + 30.0 * t) % 360.0, 11.0, BLUE)
            action = solver.on_observation(look(t, needle, sparks))
            if action is not None and action.kind == "click":
                clicks.append(action)
        assert not clicks, "дрейфующие искры приняты за цель"


class TestOcclusion:
    """Подошедшая стрелка закрывает цель собой — это не повод снимать план.

    Синий сектор виден лишь на 53% кадров, когда стрелка ближе 12°, против
    94% вдали (замерено на боевых записях). Снимать план по такому
    исчезновению значило отменять выстрел в последние 100 мс перед прилётом.
    """

    def approach(self, solver, target: Sector, until_deg: float, dt: float = 0.015):
        """Вести стрелку к цели, пока не подойдёт ближе until_deg.

        Движение обязано быть непрерывным: скачок угла солвер справедливо
        читает как смену темпа и снимает план сам, безотносительно тени.
        """
        actions, t, angle = [], 0.0, 0.0
        while (target.angle - angle) > until_deg:
            actions.append(solver.on_observation(look(t, angle, target)))
            t += dt
            angle += SPEED * dt
        return [a for a in actions if a is not None], t, angle

    def test_plan_survives_while_the_needle_covers_the_target(self):
        solver = make(cooldown_s=0.0)
        target = sector(60.0, 24.0, BLUE)
        solver._sector_history.appendleft((-0.3, -SPEED * 0.3 % 360.0, (target,)))
        actions, t, angle = self.approach(solver, target, until_deg=12.0)
        assert actions and actions[0].kind == "click"
        # Стрелка почти у цели, а сектора в кадре нет: его закрыла собой она.
        assert solver.on_observation(look(t, angle)) is None

    def test_plan_is_dropped_when_the_target_vanishes_far_away(self):
        solver = make(cooldown_s=0.0)
        target = sector(60.0, 24.0, BLUE)
        solver._sector_history.appendleft((-0.3, -SPEED * 0.3 % 360.0, (target,)))
        actions, t, angle = self.approach(solver, target, until_deg=40.0)
        assert actions and actions[0].kind == "click"
        # Стрелке ещё далеко, а цели уже нет — значит её правда не стало.
        cancel = solver.on_observation(look(t, angle))
        assert cancel is not None and cancel.kind == "cancel"


class TestSafety:
    def test_satisfies_solver_protocol(self):
        assert isinstance(make(), Solver)

    def test_ignores_unrecognised_frames(self):
        assert make().on_observation(None) is None

    def test_no_action_without_speed(self):
        solver = make()
        assert solver.on_observation(look(0.0, 10.0, sector(90.0))) is None

    def test_no_action_when_needle_is_still(self):
        """Стрелка стоит — прогноз бессмысленен, делить на ноль нельзя."""
        solver = make()
        for i in range(5):
            solver.on_observation(look(0.015 * i, 40.0, sector(90.0)))
        assert solver.on_observation(look(0.1, 40.0, sector(90.0))) is None

    def test_reset_clears_everything(self):
        solver = make()
        sweep(solver, 0.0, sector(150.0), steps=5)
        solver.reset()
        assert solver.speed_deg_s is None

    def test_reason_is_human_readable(self):
        solver = make()
        actions = sweep(solver, 0.0, sector(70.0, 24.0, BLUE), steps=4)
        assert actions
        assert "blue" in actions[0].reason and "прилёт" in actions[0].reason
