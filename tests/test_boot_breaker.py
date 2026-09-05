"""Тесты детектора и решателя «Сапожного сноса» (T-28, T-29).

Кадры синтетические: поле, сапог и тележка рисуются теми же цветами, что
замерены по записи `20260901-175357`. Сама запись не сохранилась (сырые кадры
весят десятки мегабайт в секунду), поэтому числа из неё живут в константах
модуля и в [разборе](../docs/minigames/boot-breaker.md), а тесты проверяют,
что логика на этих числах работает.

Ввод наружу не уходит: решатель только возвращает направление.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from solver.capture.base import Frame
from solver.solvers.boot_breaker import BootBreakerSolver
from solver.vision.boot_breaker import BootBreakerDetector, BootObservation

SIZE = (797, 798)
BACKGROUND = (40, 20, 18)          # тёмно-красная арка
BOOT_COLOUR = (215, 160, 60)       # тёплый золотой
BREAKABLE = (35, 93, 165)          # синий кирпич, S≈206
SOLID = (102, 143, 168)            # серый кирпич, S≈119
CART_COLOUR = (40, 90, 200)


def blank() -> np.ndarray:
    image = np.zeros((*SIZE, 3), np.uint8)
    image[:, :] = BACKGROUND
    return image


def with_boot(image: np.ndarray, x: int, y: int) -> np.ndarray:
    cv2.circle(image, (x, y), 9, BOOT_COLOUR, -1)
    return image


def with_cart(image: np.ndarray, centre: int) -> np.ndarray:
    top = int(SIZE[0] * 0.87)
    cv2.rectangle(image, (centre - 57, top), (centre + 57, top + 40), CART_COLOUR, -1)
    return image


def with_bricks(image: np.ndarray, breakable: int = 0, solid: int = 0) -> np.ndarray:
    x = 150
    for _ in range(breakable):
        cv2.rectangle(image, (x, 120), (x + 40, 145), BREAKABLE, -1)
        x += 50
    x = 150
    for _ in range(solid):
        cv2.rectangle(image, (x, 160), (x + 40, 185), SOLID, -1)
        x += 50
    return image


def frame_of(image: np.ndarray, t: float = 0.0, index: int = 0) -> Frame:
    return Frame(image=image, t=t, index=index)


def observation(t: float, *, boot: float | None, cart: float | None,
                breakable: int = 500, solid: int = 100,
                moved: bool = True) -> BootObservation:
    """Наблюдение с одним кандидатом.

    `moved=True` по умолчанию: слежение начинается только с движущегося
    кандидата, потому что самые крупные тёплые пятна как раз неподвижные —
    это арка и край тележки.
    """
    place = (boot, 300.0) if boot is not None else None
    return BootObservation(t=t, boot=place,
                           candidates=((boot, 300.0, moved),) if boot is not None else (),
                           cart=cart, breakable=breakable, solid=solid)


class TestDetector:
    def test_finds_a_moving_boot(self):
        previous = with_cart(blank(), 400)
        current = with_boot(with_cart(blank(), 400), 300, 350)
        result = BootBreakerDetector().detect(frame_of(current), frame_of(previous))
        assert result.boot is not None
        assert abs(result.boot[0] - 300) < 6 and abs(result.boot[1] - 350) < 6

    def test_without_a_previous_frame_nothing_is_marked_as_moved(self):
        """Кандидаты отдаются и без прошлого кадра, но признак движения без
        него взять неоткуда — и врать о нём нельзя."""
        image = with_boot(blank(), 300, 350)
        result = BootBreakerDetector().detect(frame_of(image))
        assert result.candidates
        assert all(not moved for _, _, moved in result.candidates)

    def test_movement_marks_a_candidate_without_filtering_it(self):
        """Движение помечает, но не отсеивает: по боевой записи тёплое пятно
        видно на 75% кадров, а движение — лишь на 42%, и отсев по нему стоил
        бы трёх четвертей засечек."""
        previous = blank()
        current = with_boot(blank(), 300, 350)
        moved = BootBreakerDetector().detect(frame_of(current), frame_of(previous))
        assert any(flag for _, _, flag in moved.candidates)

        still = BootBreakerDetector().detect(frame_of(current), frame_of(current.copy()))
        assert still.candidates, "неподвижное пятно всё равно остаётся кандидатом"
        assert all(not flag for _, _, flag in still.candidates)

    def test_finds_the_cart(self):
        image = with_cart(blank(), 420)
        result = BootBreakerDetector().detect(frame_of(image))
        assert result.cart is not None and abs(result.cart - 420) < 12

    def test_tells_breakable_bricks_from_solid(self):
        """Тон у них одинаковый, различает насыщенность: серые 119, синие 206."""
        result = BootBreakerDetector().detect(frame_of(with_bricks(blank(), breakable=3)))
        assert result.breakable > 1000 and result.solid < 100

        result = BootBreakerDetector().detect(frame_of(with_bricks(blank(), solid=3)))
        assert result.solid > 1000 and result.breakable < 100

    def test_counts_all_bricks_regardless_of_shade(self):
        """Цвет неуязвимость не выдаёт: на четвёртом уровне всё поле блёклое,
        и оно прекрасно сносится. Считать надо всю площадь кирпичей."""
        blue = BootBreakerDetector().detect(frame_of(with_bricks(blank(), breakable=3)))
        grey = BootBreakerDetector().detect(frame_of(with_bricks(blank(), solid=3)))
        assert blue.bricks > 1000 and grey.bricks > 1000
        assert BootBreakerDetector().detect(frame_of(blank())).bricks < 100


class TestSolver:
    def test_drives_towards_the_boot(self):
        solver = BootBreakerSolver()
        action = solver.on_observation(observation(1.0, boot=500, cart=300))
        assert action is not None and action.detail["direction"] == 1

        solver = BootBreakerSolver()
        action = solver.on_observation(observation(1.0, boot=200, cart=400))
        assert action.detail["direction"] == -1

    def test_deadband_keeps_it_still(self):
        """Тележка проходит 32 px за кадр — без мёртвой зоны она заколеблется
        вокруг цели, дёргая клавиши каждый кадр."""
        solver = BootBreakerSolver()
        assert solver.on_observation(observation(1.0, boot=415, cart=400)) is None

    def test_only_changes_are_reported(self):
        solver = BootBreakerSolver()
        first = solver.on_observation(observation(1.0, boot=600, cart=300))
        assert first is not None
        assert solver.on_observation(observation(1.02, boot=600, cart=320)) is None

    def test_keeps_the_last_target_briefly(self):
        """Сапог теряется на каждом шестом кадре, и бросать руль на это время
        хуже, чем доехать туда, где его видели."""
        solver = BootBreakerSolver()
        solver.on_observation(observation(1.0, boot=600, cart=300))
        assert solver.on_observation(observation(1.1, boot=None, cart=320)) is None
        assert solver._direction == 1

    def test_stops_when_the_boot_is_long_gone(self):
        solver = BootBreakerSolver()
        solver.on_observation(observation(1.0, boot=600, cart=300))
        action = solver.on_observation(observation(2.0, boot=None, cart=320))
        assert action is not None and action.detail["direction"] == 0

    def test_reports_a_dead_end_when_bricks_stop_falling(self):
        """Тупик — это когда кирпичей не убавляется, а не когда они серые."""
        solver = BootBreakerSolver(stuck_s=1.0)
        for step in range(12):
            solver.on_observation(observation(1.0 + step * 0.2, boot=400, cart=400,
                                              breakable=5000, solid=0))
        assert solver.stuck

    def test_falling_bricks_are_not_a_dead_end(self):
        """Пока площадь кирпичей убывает, сапог до них достаёт."""
        solver = BootBreakerSolver(stuck_s=1.0)
        for step in range(12):
            solver.on_observation(observation(1.0 + step * 0.2, boot=400, cart=400,
                                              breakable=5000 - step * 500, solid=0))
        assert not solver.stuck

    def test_waiting_for_the_launch_is_noticed(self):
        """Между уровнями игра просит «выбрать позицию» и ждёт мыши. Возить
        тележку в это время бессмысленно, и молчать об этом тоже."""
        solver = BootBreakerSolver()
        solver.on_observation(observation(1.0, boot=400, cart=400))
        for step in range(1, 12):
            solver.on_observation(observation(1.0 + step * 0.5, boot=None, cart=400))
        assert solver.waiting

    def test_a_frozen_track_is_dropped(self):
        """Сапог не стоит никогда. Залипнув на неподвижном тепле, слежение
        парковало тележку под ним — со стороны «бот замер и ничего не делает».
        """
        from solver.solvers.boot_breaker import STILL_S

        solver = BootBreakerSolver()
        # След начинается с движущегося кандидата — иначе он и не начнётся.
        solver.on_observation(BootObservation(
            t=1.0, boot=(400.0, 300.0), candidates=((400.0, 300.0, True),),
            cart=400.0, breakable=500, solid=100))
        assert solver._boot is not None

        # Дальше пятно стоит на месте: настоящий сапог так себя не ведёт.
        moment = 1.0
        for _ in range(4):
            moment += STILL_S / 3
            solver.on_observation(BootObservation(
                t=moment, boot=(400.0, 300.0), candidates=((400.0, 300.0, False),),
                cart=400.0, breakable=500, solid=100))

        # Появился живой кандидат в стороне: замёрзший след надо отпустить.
        action = solver.on_observation(BootObservation(
            t=moment + 0.05, boot=(400.0, 300.0),
            candidates=((400.0, 300.0, False), (600.0, 320.0, True)),
            cart=400.0, breakable=500, solid=100))
        assert action is not None and action.detail["direction"] == 1

    def test_ignores_foreign_observations(self):
        assert BootBreakerSolver().on_observation(None) is None


class TestEndToEnd:
    def test_frame_to_direction(self):
        detector = BootBreakerDetector()
        solver = BootBreakerSolver()
        previous = with_cart(with_bricks(blank(), breakable=2), 300)
        current = with_boot(with_cart(with_bricks(blank(), breakable=2), 300), 520, 400)
        detector.detect(frame_of(previous), None)
        result = detector.detect(frame_of(current, t=1.0), frame_of(previous))
        action = solver.on_observation(result)
        assert action is not None and action.detail["direction"] == 1
