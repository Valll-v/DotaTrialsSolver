"""Тесты реактивного решателя (отладочный базовый алгоритм).

Наблюдения собираются вручную: изображения тут не нужны, проверяется
решение, а не распознавание.
"""

from __future__ import annotations

import pytest

from solver.solvers.base import Action, Solver
from solver.solvers.lockpick_reactive import LockpickReactiveSolver
from solver.vision.base import Observation
from solver.vision.lockpick import BLUE, GOLD, LockpickObservation, Sector

LATENCY = 0.030


def sector(angle: float, width: float = 24.0, kind: str = GOLD) -> Sector:
    return Sector(angle=angle, width=width, kind=kind)


def look(t: float, needle: float, *sectors: Sector) -> LockpickObservation:
    return LockpickObservation(
        t=t, confidence=1.0, values={}, needle=needle, sectors=tuple(sectors)
    )


def make(**kwargs) -> LockpickReactiveSolver:
    kwargs.setdefault("latency_s", LATENCY)
    return LockpickReactiveSolver(**kwargs)


def feed(solver: LockpickReactiveSolver, frames) -> list[Action]:
    return [a for a in (solver.on_observation(f) for f in frames) if a is not None]


class TestBasics:
    def test_satisfies_solver_protocol(self):
        assert isinstance(make(), Solver)

    def test_clicks_when_needle_is_inside_a_sector(self):
        solver = make()
        # Скорость как на записи, ~128°/с: при вымышленных 900°/с защита от
        # вылета срабатывает и клика не будет — правильно, но проверяет не то.
        solver.on_observation(look(0.00, 80.0, sector(100.0)))
        action = solver.on_observation(look(0.14, 98.0, sector(100.0)))
        assert action is not None
        assert action.kind == "click" and action.button == "left"

    def test_does_not_click_outside_a_sector(self):
        solver = make()
        solver.on_observation(look(0.00, 40.0, sector(100.0)))
        assert solver.on_observation(look(0.02, 60.0, sector(100.0))) is None

    def test_ignores_unrecognised_frames(self):
        """Кадр не распознан — обычно эпизод, где стрелки нет вовсе."""
        assert make().on_observation(None) is None
        assert make().on_observation(Observation(t=1.0)) is None

    def test_action_explains_itself(self):
        """PRD Р5: промах должен быть разбираем, значит причина обязательна."""
        solver = make()
        solver.on_observation(look(0.00, 80.0, sector(100.0, kind=BLUE)))
        action = solver.on_observation(look(0.14, 98.0, sector(100.0, kind=BLUE)))
        assert action is not None
        assert "blue" in action.reason
        assert action.detail["needle"] == pytest.approx(98.0)
        assert action.detail["kind"] == BLUE


class TestSpeedEstimate:
    def test_unknown_until_two_observations(self):
        solver = make()
        assert solver.speed_deg_s is None
        solver.on_observation(look(0.0, 10.0))
        assert solver.speed_deg_s is None

    def test_sign_follows_direction(self):
        solver = make()
        solver.on_observation(look(0.0, 10.0))
        solver.on_observation(look(0.1, 20.0))
        assert solver.speed_deg_s == pytest.approx(100.0)
        solver.reset()
        solver.on_observation(look(0.0, 20.0))
        solver.on_observation(look(0.1, 10.0))
        assert solver.speed_deg_s == pytest.approx(-100.0)

    def test_wraparound_does_not_explode(self):
        """Переход через ноль не должен выглядеть как скачок на 350°."""
        solver = make()
        solver.on_observation(look(0.0, 355.0))
        solver.on_observation(look(0.1, 5.0))
        assert solver.speed_deg_s == pytest.approx(100.0)


class TestLatencyGuard:
    def test_skips_when_needle_would_leave_before_the_click_lands(self):
        """Единственная уступка точности: клик долетает через D.

        У дальнего края сектора стрелка успевает выйти, и нажатие уходит
        в пустоту.
        """
        solver = make(latency_s=0.100)
        solver.on_observation(look(0.00, 80.0, sector(100.0, width=24.0)))
        # Стрелка у самого дальнего края, скорость 200°/с: за 100 мс уедет на 20°.
        assert solver.on_observation(look(0.05, 110.0, sector(100.0, width=24.0))) is None
        assert solver.skipped_would_exit == 1

    def test_clicks_at_the_near_edge(self):
        """У ближнего края задержка работает на нас: клик прилетит внутрь."""
        solver = make(latency_s=0.030)
        solver.on_observation(look(0.00, 70.0, sector(100.0, width=24.0)))
        assert solver.on_observation(look(0.05, 89.0, sector(100.0, width=24.0))) is not None

    def test_clicks_without_speed_estimate(self):
        """Первое наблюдение внутри сектора: скорости ещё нет, но упускать
        цель из-за этого не стоит.
        """
        solver = make()
        assert solver.on_observation(look(0.0, 100.0, sector(100.0))) is not None


class TestCooldown:
    def test_does_not_spam_while_crossing(self):
        """Стрелка идёт сквозь сектор ~170 мс: без остывания это два
        десятка кликов подряд.
        """
        solver = make(cooldown_s=0.30)
        frames = [look(i * 0.01, 90.0 + i, sector(100.0, width=24.0)) for i in range(20)]
        assert len(feed(solver, frames)) == 1
        assert solver.skipped_cooldown > 0

    def test_clicks_again_after_cooldown(self):
        solver = make(cooldown_s=0.10)
        first = solver.on_observation(look(0.0, 100.0, sector(100.0)))
        blocked = solver.on_observation(look(0.05, 100.0, sector(100.0)))
        later = solver.on_observation(look(0.5, 100.0, sector(100.0)))
        assert first is not None and blocked is None and later is not None

    def test_reset_clears_cooldown_and_history(self):
        solver = make(cooldown_s=1.0)
        solver.on_observation(look(0.0, 100.0, sector(100.0)))
        solver.reset()
        assert solver.speed_deg_s is None
        assert solver.on_observation(look(0.1, 100.0, sector(100.0))) is not None


class TestTargetChoice:
    def test_prefers_blue_when_both_are_under_the_needle(self):
        """Синие продлевают партию — время единственный расходуемый ресурс."""
        solver = make()
        both = (sector(100.0, 24.0, GOLD), sector(100.0, 24.0, BLUE))
        action = solver.on_observation(look(0.0, 100.0, *both))
        assert action is not None and action.detail["kind"] == BLUE

    def test_can_be_told_not_to_prefer_blue(self):
        solver = make(prefer_blue=False)
        both = (sector(100.0, 24.0, GOLD), sector(100.0, 24.0, BLUE))
        action = solver.on_observation(look(0.0, 100.0, *both))
        assert action is not None and action.detail["kind"] == GOLD

    def test_picks_the_sector_actually_under_the_needle(self):
        solver = make()
        action = solver.on_observation(
            look(0.0, 200.0, sector(100.0, 24.0, BLUE), sector(200.0, 24.0, GOLD))
        )
        assert action is not None
        assert action.detail["sector"] == pytest.approx(200.0)

    def test_wraparound_sector_is_matched(self):
        solver = make()
        action = solver.on_observation(look(0.0, 357.0, sector(2.0, 20.0, GOLD)))
        assert action is not None


class TestSummary:
    def test_counts_are_reported(self):
        solver = make(cooldown_s=0.5)
        feed(solver, [look(i * 0.01, 100.0, sector(100.0)) for i in range(10)])
        text = solver.summary()
        assert "кликов 1" in text and "остывание" in text
