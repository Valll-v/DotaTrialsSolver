"""Тесты детектора «Взлома замка» (T-16).

Основные проверки идут на синтетическом циферблате: он детерминирован,
коммитится вместе с кодом и проверяет ровно алгоритм. Настоящая запись
весит сотни мегабайт, в репозиторий не попадает (FR-SEC-5), поэтому тест на
ней опциональный — пропускается, если записи нет.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from solver.capture.base import Frame
from solver.config import RECORDINGS_DIR
from solver.vision.base import Detector
from solver.vision.lockpick import (
    BLUE,
    GOLD,
    DialGeometry,
    LockpickDetector,
    LockpickObservation,
    Sector,
    estimate_geometry,
)

SIZE = 300
CENTER = (150.0, 150.0)
INNER, OUTER = 60, 120
GEOMETRY = DialGeometry(center=CENTER, radius=float(OUTER), inner=INNER - 5, outer=OUTER + 5)

# Цвета в HSV, как на записи: золото ~25, синий ~110.
# Яркость секторов взята по замеру (медиана V ~180), стрелка светится ярче —
# у неё V макс 255 против 229 у сектора. Без этой разницы стрелку поверх
# синего сектора нечем отличить в принципе, и модель была бы неверной.
HSV_COLOURS = {GOLD: (25, 200, 185), BLUE: (110, 200, 185)}
NEEDLE_BODY = (110, 190, 235)
NEEDLE_CORE = (110, 130, 255)


def from_hsv(hsv: tuple[int, int, int]) -> tuple[int, int, int]:
    value = cv2.cvtColor(np.array([[hsv]], np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    return int(value[0]), int(value[1]), int(value[2])


def bgr(kind: str) -> tuple[int, int, int]:
    return from_hsv(HSV_COLOURS[kind])


def make_dial(
    needle: float | None = 30.0,
    sectors: tuple[tuple[float, float, str], ...] = ((120.0, 22.0, GOLD),),
    *,
    needle_width: int = 4,
) -> np.ndarray:
    """Синтетический циферблат: кольцо, сектора-дуги и радиальная стрелка."""
    image = np.full((SIZE, SIZE, 3), 30, np.uint8)

    for angle, width, kind in sectors:
        # Кольцевой сегмент многоугольником, а не толстой дугой: толщина в
        # cv2.ellipse удлиняет дугу на концах на половину толщины, и
        # заказанные 22° превращались в 60° — детектор справедливо
        # отбраковывал их как слишком широкие.
        steps = np.linspace(angle - width / 2, angle + width / 2, 40)
        radians = np.deg2rad(steps)
        outer_arc = np.stack([CENTER[0] + np.cos(radians) * OUTER,
                              CENTER[1] + np.sin(radians) * OUTER], axis=1)
        inner_arc = np.stack([CENTER[0] + np.cos(radians[::-1]) * INNER,
                              CENTER[1] + np.sin(radians[::-1]) * INNER], axis=1)
        polygon = np.concatenate([outer_arc, inner_arc]).astype(np.int32)
        cv2.fillPoly(image, [polygon], bgr(kind))

    if needle is not None:
        radians = np.deg2rad(needle)
        start = (int(CENTER[0] + np.cos(radians) * INNER), int(CENTER[1] + np.sin(radians) * INNER))
        end = (int(CENTER[0] + np.cos(radians) * OUTER), int(CENTER[1] + np.sin(radians) * OUTER))
        cv2.line(image, start, end, from_hsv(NEEDLE_BODY), needle_width)
        # Ядро светится до V=255, оставаясь синим (замеренная насыщенность
        # ~130). Чисто белое ядро было бы нереалистично: оно выпадает из
        # синей маски и превращает стрелку поверх синего сектора в провал
        # вместо гребня.
        cv2.line(image, start, end, from_hsv(NEEDLE_CORE), 1)
    return image


def frame(image: np.ndarray, t: float = 100.0, index: int = 0) -> Frame:
    return Frame(image, t, index)


def detect(image: np.ndarray) -> LockpickObservation | None:
    return LockpickDetector(GEOMETRY).detect(frame(image))


def angle_error(measured: float, expected: float) -> float:
    return abs((measured - expected + 180) % 360 - 180)


class TestNeedle:
    @pytest.mark.parametrize("expected", [0.0, 30.0, 95.0, 180.0, 265.0, 359.0])
    def test_angle_is_recovered(self, expected):
        observation = detect(make_dial(needle=expected, sectors=()))
        assert observation is not None
        assert angle_error(observation.needle, expected) < 3.0

    def test_angle_wraps_through_zero(self):
        """Дуга через ноль градусов не должна разрезаться пополам."""
        observation = detect(make_dial(needle=1.0, sectors=()))
        assert observation is not None
        assert angle_error(observation.needle, 1.0) < 3.0

    def test_missing_needle_gives_none(self):
        """Sanity-check (FR-VIS-4): стрелки нет — значит в кадре не игра.

        На записи это три эпизода сразу после попадания: стрелка не
        отрисована вовсе. Выдать угол по такому кадру значило бы подсунуть
        солверу правдоподобный мусор.
        """
        assert detect(make_dial(needle=None, sectors=((120.0, 22.0, GOLD),))) is None

    def test_empty_frame_gives_none(self):
        assert detect(np.zeros((SIZE, SIZE, 3), np.uint8)) is None


class TestNeedleOverBlueSector:
    """Ключевой случай: стрелка и синие сектора одного цвета и в одном кольце.

    Радиус их не разделяет — распределения совпадают. Разделяет угловая
    ширина, и именно ради этого случая стоит морфологический top-hat.
    """

    def test_needle_is_found_on_top_of_a_blue_sector(self):
        observation = detect(make_dial(needle=120.0, sectors=((120.0, 24.0, BLUE),)))
        assert observation is not None
        assert angle_error(observation.needle, 120.0) < 4.0

    def test_blue_sector_survives_the_needle(self):
        observation = detect(make_dial(needle=120.0, sectors=((120.0, 24.0, BLUE),)))
        assert observation is not None
        blues = [s for s in observation.sectors if s.kind == BLUE]
        assert len(blues) == 1
        assert angle_error(blues[0].angle, 120.0) < 5.0

    def test_needle_next_to_a_blue_sector(self):
        observation = detect(make_dial(needle=90.0, sectors=((120.0, 24.0, BLUE),)))
        assert observation is not None
        assert angle_error(observation.needle, 90.0) < 4.0


class TestSectors:
    def test_gold_sector_is_found(self):
        observation = detect(make_dial(needle=10.0, sectors=((200.0, 22.0, GOLD),)))
        assert observation is not None
        golds = [s for s in observation.sectors if s.kind == GOLD]
        assert len(golds) == 1
        assert angle_error(golds[0].angle, 200.0) < 5.0
        assert 15.0 < golds[0].width < 30.0

    def test_two_sectors_are_kept_apart(self):
        observation = detect(
            make_dial(needle=10.0, sectors=((120.0, 20.0, GOLD), (200.0, 20.0, GOLD)))
        )
        assert observation is not None
        assert len({round(s.angle / 10) for s in observation.sectors}) == 2

    def test_mixed_colours_are_labelled(self):
        observation = detect(
            make_dial(needle=10.0, sectors=((120.0, 20.0, GOLD), (240.0, 20.0, BLUE)))
        )
        assert observation is not None
        kinds = {s.kind for s in observation.sectors}
        assert kinds == {GOLD, BLUE}

    def test_overly_wide_arc_is_rejected(self):
        """Дуга шире сорока градусов — эффект попадания, а не цель.

        На записи такие вспышки расплывались до 86°, и принять их за цель
        значило бы увести солвера в пустоту.
        """
        detector = LockpickDetector(GEOMETRY)
        observation = detector.detect(frame(make_dial(needle=10.0, sectors=((200.0, 80.0, GOLD),))))
        assert observation is not None
        assert not observation.sectors
        assert detector.rejected_wide == 1

    def test_narrow_speck_is_not_a_sector(self):
        observation = detect(make_dial(needle=10.0, sectors=((200.0, 3.0, GOLD),)))
        assert observation is not None
        assert not observation.sectors


class TestSector:
    def test_contains_handles_wraparound(self):
        sector = Sector(angle=2.0, width=20.0, kind=GOLD)
        assert sector.contains(355.0)
        assert sector.contains(10.0)
        assert not sector.contains(20.0)

    def test_margin_widens_the_window(self):
        sector = Sector(angle=100.0, width=10.0, kind=GOLD)
        assert not sector.contains(110.0)
        assert sector.contains(110.0, margin=6.0)

    def test_blue_sector_grants_time(self):
        """Синие продлевают партию — время единственный расходуемый ресурс."""
        assert Sector(angle=0, width=20, kind=BLUE).reward_time == 1.5
        assert Sector(angle=0, width=20, kind=GOLD).reward_time == 0.0


class TestObservation:
    def test_sector_at_needle(self):
        observation = detect(make_dial(needle=120.0, sectors=((120.0, 24.0, GOLD),)))
        assert observation is not None
        assert observation.sector_at() is not None

    def test_no_sector_under_needle(self):
        observation = detect(make_dial(needle=10.0, sectors=((200.0, 22.0, GOLD),)))
        assert observation is not None
        assert observation.sector_at() is None

    def test_satisfies_detector_protocol(self):
        assert isinstance(LockpickDetector(GEOMETRY), Detector)

    def test_observation_time_is_the_frame_time(self):
        observation = LockpickDetector(GEOMETRY).detect(frame(make_dial(), t=4321.5))
        assert observation is not None and observation.t == 4321.5


class TestStateless:
    def test_same_frame_gives_same_answer_in_any_order(self):
        """FR-VIS-6: состояние сделало бы голден-тесты бессмысленными."""
        detector = LockpickDetector(GEOMETRY)
        images = [make_dial(needle=a, sectors=((120.0, 20.0, GOLD),)) for a in (10, 80, 200, 300)]
        forward = [detector.detect(frame(i)).needle for i in images]
        backward = [detector.detect(frame(i)).needle for i in reversed(images)]
        assert forward == list(reversed(backward))


class TestGeometry:
    def test_estimated_from_rotating_frames(self):
        """Центр берётся по следу стрелки: она обходит круг целиком."""
        images = [make_dial(needle=a, sectors=()) for a in range(0, 360, 5)]
        geometry = estimate_geometry(images, threshold=15.0)
        assert abs(geometry.center[0] - CENTER[0]) < 6
        assert abs(geometry.center[1] - CENTER[1]) < 6
        assert geometry.inner < INNER + 15
        assert geometry.outer > OUTER - 15

    def test_too_few_frames_is_refused(self):
        with pytest.raises(ValueError, match="хотя бы 8"):
            estimate_geometry([make_dial()] * 3)

    def test_static_frames_are_refused(self):
        """Без движения кольцо не найти — лучше сказать прямо."""
        with pytest.raises(ValueError, match="движения"):
            estimate_geometry([make_dial(needle=30.0)] * 12)


class TestAnnotate:
    def test_returns_a_copy_and_draws(self):
        image = make_dial()
        original = image.copy()
        detector = LockpickDetector(GEOMETRY)
        canvas = detector.annotate(frame(image), detector.detect(frame(image)))
        assert np.array_equal(image, original), "annotate испортил исходный кадр"
        assert not np.array_equal(canvas, image)

    def test_works_without_observation(self):
        detector = LockpickDetector(GEOMETRY)
        assert detector.annotate(frame(make_dial()), None).shape == (SIZE, SIZE, 3)


@pytest.mark.skipif(
    not list(RECORDINGS_DIR.glob("*lockpick*")) if RECORDINGS_DIR.exists() else True,
    reason="нет записи lockpick (в репозиторий не коммитится)",
)
class TestAgainstRealRecording:
    """Голден-проверка на настоящей записи, если она есть на машине."""

    def observations(self):
        from solver.recording.player import open_recording

        directory = sorted(RECORDINGS_DIR.glob("*lockpick*"))[-1]
        with open_recording(directory) as player:
            total = player.frame_count
            sample = [player.frame_at(i).image for i in np.linspace(0, total - 1, 40).astype(int)]
            detector = LockpickDetector(estimate_geometry(sample))
            found = [detector.detect(player.frame_at(i)) for i in range(total)]
        return detector, found

    def test_needle_found_on_most_frames(self):
        detector, found = self.observations()
        rate = sum(o is not None for o in found) / len(found)
        # Потери — три эпизода, где стрелка не отрисована вовсе.
        assert rate > 0.88, f"стрелка найдена лишь на {rate:.1%} кадров"

    def test_fits_the_budget(self):
        detector, _ = self.observations()
        assert detector.stats.mean_ms < 5.0

    def test_sector_widths_are_plausible(self):
        _, found = self.observations()
        widths = [s.width for o in found if o for s in o.sectors]
        assert widths
        assert max(widths) <= 40.0
        assert 10.0 < float(np.median(widths)) < 30.0