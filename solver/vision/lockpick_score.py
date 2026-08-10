"""Чтение счёта и оставшегося времени с циферблата.

Без этих чисел нечем мерить качество решателя: единственным измерителем
остаётся человек, на слух, по одной партии. А разброс между прогонами при
неизменном коде доходил до полутора раз по распознаванию и восьми — по числу
кликов, так что подкрутка порогов «на глаз» лишена смысла (см. T-19).

Полноценный OCR не нужен: шрифт один, словарь — десять цифр, запятая и
пробел-разделитель тысяч.

Требования: FR-VIS-1..6, FR-OBS-3.
"""

from __future__ import annotations

import cv2
import numpy as np

from solver.config import Rect
from solver.vision.lockpick import DialGeometry

# Доли внутреннего диска, занятые надписями. Сняты с записи: подпись
# «ОСТАВШЕЕСЯ ВРЕМЯ» и число под ней занимают верхнюю половину диска,
# «СЧЁТ» и число — нижнюю.
TIME_BAND = (-0.34, 0.06)
SCORE_BAND = (0.24, 0.52)
HALF_WIDTH = 0.62


def _band(geometry: DialGeometry, band: tuple[float, float]) -> Rect:
    cx, cy = geometry.center
    radius = float(geometry.inner)
    left = int(cx - radius * HALF_WIDTH)
    right = int(cx + radius * HALF_WIDTH)
    top = int(cy + radius * band[0])
    bottom = int(cy + radius * band[1])
    return Rect(left, top, max(right, left + 1), max(bottom, top + 1))


def time_region(geometry: DialGeometry) -> Rect:
    """Прямоугольник с оставшимся временем."""
    return _band(geometry, TIME_BAND)


def score_region(geometry: DialGeometry) -> Rect:
    """Прямоугольник со счётом."""
    return _band(geometry, SCORE_BAND)


def crop(image: np.ndarray, rect: Rect) -> np.ndarray:
    """Вырезать область, прижав её к границам кадра."""
    height, width = image.shape[:2]
    left = max(rect.left, 0)
    top = max(rect.top, 0)
    right = min(rect.right, width)
    bottom = min(rect.bottom, height)
    if right <= left or bottom <= top:
        raise ValueError(f"область {rect.region} вне кадра {width}x{height}")
    return image[top:bottom, left:right]


def binarise(patch: np.ndarray) -> np.ndarray:
    """Светлые цифры на тёмном фоне -> чёрно-белая маска.

    Порог по Оцу, а не фиксированный: яркость надписи заметно меняется по
    ходу партии, как и у секторов.
    """
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def glyph_boxes(mask: np.ndarray, *, min_height_ratio: float = 0.35) -> list[Rect]:
    """Прямоугольники отдельных знаков, слева направо.

    Мелкие пятна отбрасываются по высоте: подпись над числом мельче самих
    цифр, и попадать в разбор она не должна.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    boxes = [cv2.boundingRect(c) for c in contours]
    tallest = max(h for _, _, _, h in boxes)
    kept = [
        Rect(x, y, x + w, y + h)
        for x, y, w, h in boxes
        if h >= tallest * min_height_ratio and w > 1
    ]
    return sorted(kept, key=lambda r: r.left)
