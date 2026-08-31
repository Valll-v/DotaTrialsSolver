"""Тесты чтения счёта и таймера «Взлома замка» (T-19).

Основные проверки — на синтетическом диске: цифры рендерятся из тех же
шаблонов, которыми модуль распознаёт, на холст с известной геометрией.
Это проверяет весь путь — области, бинаризацию, разбиение на знаки и
сопоставление — без записи. Голден-класс на настоящей записи опционален
и пропускается, если записи нет (FR-SEC-5).
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from solver.config import RECORDINGS_DIR
from solver.vision.lockpick import DialGeometry
from solver.vision.lockpick_score import (
    MATCH_THRESHOLD,
    SCORE_BAND,
    TEMPLATE_LABELS,
    TIME_BAND,
    _templates,
    classify_glyph,
    glyph_boxes,
    read_score,
    read_time,
    score_region,
    time_region,
)

SIZE = 460
GEOMETRY = DialGeometry(center=(207.0, 229.0), radius=155.0, inner=64, outer=153)


def glyph_image(char: str, height: int) -> np.ndarray:
    """Маска знака из ленты шаблонов, растянутая до нужной высоты."""
    stack = _templates()
    template = stack[TEMPLATE_LABELS.index(char)]
    width = int(round(height * template.shape[1] / template.shape[0]))
    mask = (template * 255).astype(np.uint8)
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)


def paint_number(canvas: np.ndarray, text: str, band: tuple[float, float], height: int) -> None:
    """Нарисовать число в полосе, как оно стоит на настоящем диске."""
    cx, cy = GEOMETRY.center
    inner = float(GEOMETRY.inner)
    top = int(cy + inner * (band[0] + band[1]) / 2 - height / 2)
    glyphs = [glyph_image(c, height) for c in text]
    gap = max(height // 8, 2)
    total = sum(g.shape[1] for g in glyphs) + gap * (len(glyphs) - 1)
    x = int(cx - total / 2)
    for glyph in glyphs:
        h, w = glyph.shape
        canvas[top:top + h, x:x + w] = np.maximum(canvas[top:top + h, x:x + w], glyph[..., None])
        x += w + gap


def make_disk(time_text: str | None, score_text: str | None) -> np.ndarray:
    """Тёмный кадр с числами в полосах таймера и счёта."""
    canvas = np.full((SIZE, SIZE, 3), 20, np.uint8)
    if time_text is not None:
        paint_number(canvas, time_text, TIME_BAND, 28)
    if score_text is not None:
        paint_number(canvas, score_text, SCORE_BAND, 14)
    return canvas


class TestTemplates:
    def test_strip_matches_labels(self):
        stack = _templates()
        assert stack.shape[0] == len(TEMPLATE_LABELS)
        assert set(TEMPLATE_LABELS) == set("0123456789")

    def test_every_template_classifies_as_itself(self):
        stack = _templates()
        for label, template in zip(TEMPLATE_LABELS, stack):
            patch = (template * 255).astype(np.uint8)
            assert classify_glyph(patch) == label

    def test_junk_is_rejected(self):
        # Диагональный штрих — кончик стрелки, заехавший в полосу.
        slash = np.zeros((30, 20), np.uint8)
        cv2.line(slash, (2, 28), (18, 2), 255, 3)
        assert classify_glyph(slash) is None

    def test_threshold_leaves_margin(self):
        # Порог обязан лежать в зазоре между «своим» (макс 0.055) и «чужим»
        # (мин 0.156) классами — иначе перекалибровать по записи.
        assert 0.06 < MATCH_THRESHOLD < 0.15


class TestRegions:
    def test_regions_disjoint_and_inside_disk(self):
        time_rect = time_region(GEOMETRY)
        score_rect = score_region(GEOMETRY)
        assert time_rect.bottom <= score_rect.top
        for rect in (time_rect, score_rect):
            assert 0 <= rect.left < rect.right <= SIZE
            assert 0 <= rect.top < rect.bottom <= SIZE

    def test_glyph_boxes_sorted_and_filtered(self):
        mask = np.zeros((40, 100), np.uint8)
        mask[5:35, 60:75] = 255    # высокий знак правее
        mask[5:35, 10:25] = 255    # высокий знак левее
        mask[28:33, 40:48] = 255   # мелочь (запятая) — отбросить
        boxes = glyph_boxes(mask)
        assert [b.left for b in boxes] == [10, 60]


class TestReading:
    def test_reads_time_with_implicit_decimal(self):
        image = make_disk("236", None)
        assert read_time(image, GEOMETRY) == 23.6

    def test_reads_single_digit_time(self):
        image = make_disk("96", None)
        assert read_time(image, GEOMETRY) == 9.6

    def test_reads_score(self):
        image = make_disk(None, "15120")
        assert read_score(image, GEOMETRY) == 15120

    def test_reads_both_from_one_frame(self):
        image = make_disk("140", "10000")
        assert read_time(image, GEOMETRY) == 14.0
        assert read_score(image, GEOMETRY) == 10000

    def test_empty_disk_reads_none(self):
        image = make_disk(None, None)
        assert read_time(image, GEOMETRY) is None
        assert read_score(image, GEOMETRY) is None

    def test_junk_glyph_poisons_whole_reading(self):
        # Частично прочитанное число опаснее отказа: «1 000» без единицы —
        # правдоподобные 000.
        image = make_disk("236", None)
        rect = time_region(GEOMETRY)
        cv2.line(image, (rect.right - 14, rect.bottom - 2), (rect.right - 2, rect.top + 2),
                 (255, 255, 255), 3)
        assert read_time(image, GEOMETRY) is None


# Голден-данные привязаны к конкретной записи: и разметка кадров, и
# геометрия. Геометрия выверена глазами и зашита числом, а не считается
# заново estimate_geometry: оценка по движению зависит от выборки кадров
# (на 40 кадрах центр уехал на 25 px от выверенного), и тест с плавающей
# геометрией проверял бы не чтение цифр, а стабильность калибровки.
GOLDEN_RECORDING = "20260810-040720-lockpick"
GOLDEN_GEOMETRY = DialGeometry(
    center=(206.8, 228.7), radius=155.0, inner=64, outer=153
)


@pytest.fixture(scope="module")
def readings():
    directory = RECORDINGS_DIR / GOLDEN_RECORDING
    if not directory.is_dir():
        pytest.skip(f"нет записи {GOLDEN_RECORDING} (в репозиторий не коммитится)")
    from solver.recording.player import open_recording

    with open_recording(directory) as player:
        rows = []
        for i in range(player.frame_count):
            image = np.asarray(player.frame_at(i).image)
            rows.append((i, read_time(image, GOLDEN_GEOMETRY), read_score(image, GOLDEN_GEOMETRY)))
    return rows


class TestAgainstRealRecording:
    """Голден-проверка на настоящей записи, если она есть на машине."""

    # Размечено вручную по кадрам записи 20260810-040720-lockpick.
    # На кадре 624 по области счёта проходит кончик стрелки — честный ответ
    # на такой кадр None, а не «10 000, прочитанные сквозь штрих».
    EXPECTED = {
        0: (23.6, 5000),
        249: (19.6, 7560),
        624: (14.0, None),
        999: (11.8, 13000),
        1374: (9.6, 17000),
    }

    def test_marked_frames_read_exactly(self, readings):
        by_frame = {i: (t, s) for i, t, s in readings}
        for frame, expected in self.EXPECTED.items():
            assert by_frame[frame] == expected, f"кадр {frame}"

    def test_read_rate(self, readings):
        total = len(readings)
        times = sum(1 for _, t, _ in readings if t is not None)
        scores = sum(1 for _, _, s in readings if s is not None)
        assert times / total > 0.95
        assert scores / total > 0.9

    def test_time_never_jumps_up_except_bonus(self, readings):
        times = [(i, t) for i, t, _ in readings if t is not None]
        for (_, t0), (i1, t1) in zip(times, times[1:]):
            if t1 > t0 + 0.05:
                assert 1.0 <= t1 - t0 <= 2.0, f"кадр {i1}: {t0} -> {t1}"

    def test_score_never_decreases(self, readings):
        scores = [(i, s) for i, _, s in readings if s is not None]
        for (_, s0), (i1, s1) in zip(scores, scores[1:]):
            assert s1 >= s0, f"кадр {i1}: {s0} -> {s1}"
