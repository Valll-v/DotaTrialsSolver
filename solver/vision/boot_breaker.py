"""Детектор «Сапожного сноса»: сапог, тележка и остаток сносимых кирпичей.

Три измерения, и каждое опирается на свой признак — общего у них только поле.

**Сапог ищется по теплу, а движение лишь подсказывает.** Первая версия
требовала обоих признаков сразу и теряла три четверти кадров: по записи
боевого прогона тёплое пятно есть на 75% кадров, а движение — лишь на 42%,
и их пересечение дало жалкие 26%. Движение оказалось слабым признаком —
сапог мал, тёмен и между соседними кадрами перекрывает сам себя.

Поэтому детектор возвращает **всех** тёплых кандидатов, помечая, кто из них
двигался, а выбирает из них солвер — по непрерывности траектории. Так и
задумано разделение: у детектора состояния нет, история живёт в солвере
(FR-VIS-6).

**Полоса тележки исключена из поиска.** Тележка тоже тёплая и тоже движется,
и без отсечки детектор находил её: в первом боевом прогоне 40% засечек были
физически невозможными скачками, а медиана Y лежала ровно на тележке. Бот
гонялся за собственной тележкой.

Прошлый кадр приходит **аргументом**, а не хранится внутри: состояния между
вызовами у детектора нет (FR-VIS-6), историю держит вызывающий. Разбор при
этом остаётся воспроизводимым покадрово — а значит проверяемым голден-тестом.

**Цвет кирпича неуязвимость не выдаёт.** Правило «серый значит неуязвимый»
я вывел по третьему уровню и оно не пережило четвёртого: там всё поле выложено
серыми, и они прекрасно сносятся — счёт растёт. Поэтому счётчики `breakable` и
`solid` остались как есть (это просто площадь кирпичей двух оттенков), но
судить по ним о тупике нельзя. Тупик определяет солвер и по другому признаку:
кирпичей на поле не убавляется.

Требования: FR-VIS-1…6.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from solver.capture.base import Frame
from solver.vision.base import Observation

log = logging.getLogger(__name__)

# Поле в долях кадра. Замерено по записи 20260901-175357 (ROI 798×797):
# колонны на x 135 и 665, интерфейс кончается на y 90, низ на 790.
FIELD = (135 / 798, 90 / 797, 665 / 798, 790 / 797)

# Полоса, в которой ездит тележка, в долях высоты кадра.
CART_BAND = (690 / 797, 775 / 797)

# Сапог: тёплый (жёлто-оранжевый) и движущийся.
BOOT_HUE = (8, 35)
BOOT_SATURATION = 80
BOOT_VALUE = 150
MOTION_THRESHOLD = 45

# Сколько тёплых пятен отдавать солверу. Больше пяти не нужно: выбирать он
# будет по близости к прошлому положению, а не перебором.
MAX_CANDIDATES = 5

# Кирпичи. Тон у сносимых и неуязвимых одинаковый, делит насыщенность:
# серые 119, синие 181…206. Порог посередине зазора.
BRICK_HUE = (95, 115)
BRICK_SATURATION_SPLIT = 150
BRICK_VALUE = 120


@dataclass(frozen=True, slots=True, kw_only=True)
class BootObservation(Observation):
    """Что видно на поле. None — объект в этом кадре не найден."""

    field: tuple[int, int, int, int] = (0, 0, 0, 0)   # left, top, right, bottom
    cart_line: int = 0                           # Y, на котором ловит тележка
    boot: tuple[float, float] | None = None      # самый крупный кандидат
    candidates: tuple[tuple[float, float, bool], ...] = ()   # (x, y, двигался ли)
    cart: float | None = None          # центр тележки по X
    breakable: int = 0                 # пикселей насыщенно-синих кирпичей
    solid: int = 0                     # пикселей блёклых кирпичей

    @property
    def bricks(self) -> int:
        """Вся площадь кирпичей. Именно она убывает, когда игра идёт.

        Делить кирпичи на сносимые и неуязвимые по цвету не выходит: на
        четвёртом уровне всё поле выложено блёклыми, и они сносятся.
        """
        return self.breakable + self.solid


class BootBreakerDetector:
    """Сапог, тележка и кирпичи по кадру."""

    name = "boot-breaker"

    def __init__(self, *, field: tuple[float, float, float, float] = FIELD,
                 cart_band: tuple[float, float] = CART_BAND) -> None:
        self.field = field
        self.cart_band = cart_band
        self.frames = 0
        self.boot_seen = 0

    def bounds(self, shape: tuple[int, int]) -> tuple[int, int, int, int]:
        """Поле в пикселях для кадра такого размера."""
        height, width = shape[:2]
        left, top, right, bottom = self.field
        return (int(left * width), int(top * height),
                int(right * width), int(bottom * height))

    def detect(self, frame: Frame, previous: Frame | None = None) -> BootObservation:
        """Разбор кадра. `previous` нужен, чтобы отделить сапог от фона.

        Без прошлого кадра сапог не ищется вовсе: тёплых пятен на арке
        хватает, и выдавать одно из них за сапог — худший исход, чем честное
        «не вижу».
        """
        image = np.asarray(frame.image)
        self.frames += 1
        left, top, right, bottom = self.bounds(image.shape)
        field = image[top:bottom, left:right]
        hsv = cv2.cvtColor(field, cv2.COLOR_RGB2HSV)

        # Сапог ищется НАД полосой тележки. Сама тележка тоже тёплая и тоже
        # движется, так что без этой отсечки детектор находит её и выдаёт за
        # сапог — бот начинает гоняться за собственной тележкой.
        cart_top = int(self.cart_band[0] * image.shape[0])
        boot_bottom = max(top + 1, min(bottom, cart_top))
        above = image[top:boot_bottom, left:right]
        before = (np.asarray(previous.image)[top:boot_bottom, left:right]
                  if previous is not None else None)
        found = self._candidates(above, before)
        candidates = tuple((x + left, y + top, moved) for x, y, moved in found)
        boot = (candidates[0][0], candidates[0][1]) if candidates else None
        if boot is not None:
            self.boot_seen += 1

        breakable, solid = self._bricks(hsv)
        return BootObservation(
            t=frame.t,
            field=(left, top, right, bottom),
            cart_line=cart_top,
            boot=boot,
            candidates=candidates,
            cart=self._find_cart(image, left, right),
            breakable=breakable,
            solid=solid,
        )

    def _candidates(self, field: np.ndarray,
                    previous: np.ndarray | None) -> list[tuple[float, float, bool]]:
        """Тёплые пятна подходящего размера, крупные первыми.

        Движение не отсеивает, а помечает: сапог движется всегда, но между
        соседними кадрами перекрывает сам себя, и разностный кадр видит его
        лишь на 42% кадров. Отсев по движению стоил бы трёх четвертей засечек.
        """
        hsv = cv2.cvtColor(field, cv2.COLOR_RGB2HSV)
        warm = cv2.inRange(hsv, (BOOT_HUE[0], BOOT_SATURATION, BOOT_VALUE),
                           (BOOT_HUE[1], 255, 255))
        moved = None
        if previous is not None:
            moved = (np.abs(field.astype(np.int16) - previous.astype(np.int16)).sum(axis=2)
                     > MOTION_THRESHOLD)
        mask = cv2.dilate(warm, np.ones((3, 3), np.uint8))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)

        found: list[tuple[int, float, float, bool]] = []
        for index in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[index][:5])
            if area < 25 or not (4 < w < 50 and 4 < h < 50):
                continue
            shifted = bool(moved is not None and moved[labels == index].any())
            found.append((area, float(centroids[index][0]), float(centroids[index][1]), shifted))
        found.sort(key=lambda item: -item[0])
        return [(x, y, shifted) for _, x, y, shifted in found[:MAX_CANDIDATES]]

    def _find_cart(self, image: np.ndarray, left: int, right: int) -> float | None:
        """Центр тележки по X. Ищется по самому яркому синему в своей полосе."""
        height = image.shape[0]
        top = int(self.cart_band[0] * height)
        bottom = int(self.cart_band[1] * height)
        band = image[top:bottom, left:right]
        hsv = cv2.cvtColor(band, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (100, 120, 150), (125, 255, 255))
        columns = np.nonzero(mask.max(axis=0))[0]
        if len(columns) < 15:
            return None
        return float(columns.mean()) + left

    def _bricks(self, hsv: np.ndarray) -> tuple[int, int]:
        """Сколько пикселей сносимых и неуязвимых кирпичей на поле."""
        hue = hsv[:, :, 0]
        in_range = ((hue >= BRICK_HUE[0]) & (hue <= BRICK_HUE[1])
                    & (hsv[:, :, 2] >= BRICK_VALUE))
        saturation = hsv[:, :, 1]
        breakable = int(np.count_nonzero(in_range & (saturation >= BRICK_SATURATION_SPLIT)))
        solid = int(np.count_nonzero(in_range & (saturation < BRICK_SATURATION_SPLIT)))
        return breakable, solid

    def stats(self) -> str:
        if not self.frames:
            return "кадров не было"
        return (f"сапог найден на {self.boot_seen / self.frames:.0%} кадров "
                f"({self.boot_seen} из {self.frames})")

    def annotate(self, frame: Frame, observation: Observation | None) -> np.ndarray:
        """Кадр с разметкой: поле, сапог, тележка (FR-VIS-1)."""
        canvas = np.asarray(frame.image).copy()
        left, top, right, bottom = self.bounds(canvas.shape)
        cv2.rectangle(canvas, (left, top), (right, bottom), (0, 120, 0), 1)
        if not isinstance(observation, BootObservation):
            return canvas
        if observation.boot is not None:
            x, y = (int(observation.boot[0]), int(observation.boot[1]))
            cv2.circle(canvas, (x, y), 12, (0, 255, 0), 2)
        if observation.cart is not None:
            x = int(observation.cart)
            cv2.line(canvas, (x, bottom - 40), (x, bottom), (0, 200, 255), 2)
        cv2.putText(canvas, f"сносимых {observation.breakable} / целых {observation.solid}",
                    (left + 4, top + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        return canvas
