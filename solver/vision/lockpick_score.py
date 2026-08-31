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

from functools import cache
from pathlib import Path

import cv2
import numpy as np

from solver.config import Rect
from solver.vision.lockpick import DialGeometry

# Доли внутреннего диска, занятые числами; ноль — центр циферблата, единица —
# внутренний радиус кольца. Промерены по записи уже после перекалибровки
# геометрии: старые значения снимались при центре, смещённом таймером на
# 38 px вверх, и с ними в полосу счёта попадала подпись «СЧЁТ» вместо числа.
# Цифры таймера живут на -0.41..+0.11, счёта — на +0.46..+0.70; берём с
# запасом, но так, чтобы подписи («ОСТАВШЕЕСЯ ВРЕМЯ» кончается на -0.61,
# «СЧЁТ» — на +0.39) в полосы не попали: glyph_boxes отбрасывает мелочь
# только относительно самого высокого знака В полосе, и подпись без цифр
# рядом сама стала бы «самым высоким знаком».
TIME_BAND = (-0.48, 0.16)
SCORE_BAND = (0.42, 0.76)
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


# Шаблоны знаков, собранные по записи: лента нормализованных масок 16x20,
# по столбцу на шаблон. Порядок меток обязан совпадать с лентой — оба
# порождает scratchpad-скрипт сборки, менять врозь нельзя.
TEMPLATE_SIZE = (16, 20)
TEMPLATES_FILE = Path(__file__).parent / "templates" / "lockpick_digits.png"
TEMPLATE_LABELS = "000011122334444556677888899"

# Порог среднеквадратичного расстояния до ближайшего шаблона. Откалиброван
# по 10 349 знакам записи: до своего класса максимум 0.055, до чужого
# минимум 0.156, ошибок классификации ноль. 0.09 лежит в зазоре с запасом
# ~1.7x в обе стороны. Всё, что дальше порога, — не цифра (кончик стрелки,
# заехавший в область, экран результата, перекрывшее окно), и честный ответ
# на такой кадр — None, а не ближайшая похожая цифра.
MATCH_THRESHOLD = 0.09

# У таймера ровно один десятичный знак («23,6»), а запятую glyph_boxes
# отбрасывает фильтром высоты вместе с прочей мелочью. Поэтому запятая не
# распознаётся вовсе: цифры склеиваются и делятся на десять.
TIME_DIGITS = (2, 4)
SCORE_DIGITS = (1, 7)


@cache
def _templates() -> np.ndarray:
    """Лента шаблонов -> массив (число_шаблонов, высота, ширина) в 0..1."""
    strip = cv2.imread(str(TEMPLATES_FILE), cv2.IMREAD_GRAYSCALE)
    if strip is None:
        raise FileNotFoundError(f"нет файла шаблонов: {TEMPLATES_FILE.name}")
    width, height = TEMPLATE_SIZE
    expected = (height, width * len(TEMPLATE_LABELS))
    if strip.shape != expected:
        raise ValueError(
            f"{TEMPLATES_FILE.name}: размер {strip.shape[::-1]}, ожидался {expected[::-1]}; "
            f"лента и TEMPLATE_LABELS разошлись"
        )
    stack = strip.reshape(height, len(TEMPLATE_LABELS), width).transpose(1, 0, 2)
    return stack.astype(np.float32) / 255.0


def classify_glyph(patch: np.ndarray) -> str | None:
    """Знак по маске: цифра или None, если ни на один шаблон не похоже."""
    norm = cv2.resize(patch, TEMPLATE_SIZE, interpolation=cv2.INTER_AREA)
    norm = norm.astype(np.float32) / 255.0
    distances = np.mean((_templates() - norm) ** 2, axis=(1, 2))
    best = int(distances.argmin())
    if distances[best] > MATCH_THRESHOLD:
        return None
    return TEMPLATE_LABELS[best]


def _read_digits(image: np.ndarray, region: Rect, limits: tuple[int, int]) -> str | None:
    """Все знаки области слева направо; None, если хоть один не распознан.

    Отдать частично прочитанное число нельзя: «1 000» без единицы — это
    правдоподобные 000, и такой результат хуже честного отказа.
    """
    mask = binarise(crop(image, region))
    boxes = glyph_boxes(mask)
    if not limits[0] <= len(boxes) <= limits[1]:
        return None
    digits = []
    for box in boxes:
        label = classify_glyph(mask[box.top:box.bottom, box.left:box.right])
        if label is None:
            return None
        digits.append(label)
    return "".join(digits)


def read_time(image: np.ndarray, geometry: DialGeometry) -> float | None:
    """Оставшееся время с циферблата, секунды; None — не читается."""
    digits = _read_digits(image, time_region(geometry), TIME_DIGITS)
    if digits is None:
        return None
    return int(digits) / 10.0


def read_score(image: np.ndarray, geometry: DialGeometry) -> int | None:
    """Счёт с циферблата; None — не читается."""
    digits = _read_digits(image, score_region(geometry), SCORE_DIGITS)
    if digits is None:
        return None
    return int(digits)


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
