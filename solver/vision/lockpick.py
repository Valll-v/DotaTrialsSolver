"""Детектор миниигры «Взлом замка».

Механика описана в docs/minigames/lockpick.md. Коротко: по циферблату
вращается синяя стрелка, на ободе стоят сектора-цели — золотые и синие.

Главная сложность в том, что **стрелка и синие сектора одного цвета и лежат
в одном кольце**: радиус их не разделяет, распределения совпадают. Разделяет
угловая ширина — стрелка ~5°, сектор ~21°, — и решается это не порогом, а
морфологическим top-hat по угловой оси: узкий пик переживает открытие,
широкое плато нет. Стрелка находится даже когда идёт поверх синего сектора,
а то, что осталось после открытия, и есть сектора.

Требования: FR-VIS-1..6.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from solver.capture.base import Frame
from solver.vision.base import BaseDetector, Observation

log = logging.getLogger(__name__)

ANGLE_STEPS = 720          # 0.5° на столбец
DEG_PER_STEP = 360.0 / ANGLE_STEPS

GOLD = "gold"
BLUE = "blue"

# Цветовые диапазоны HSV, снятые с записи.
HUE = {GOLD: (15, 35), BLUE: (95, 130)}
MIN_SAT = {GOLD: 120, BLUE: 90}
MIN_VAL = {GOLD: 120, BLUE: 110}


@dataclass(frozen=True, slots=True)
class Sector:
    """Дуга-цель на ободе."""

    angle: float   # центр, градусы, 0 — вправо, рост по часовой
    width: float
    kind: str

    @property
    def reward_time(self) -> float:
        """Сколько секунд добавит попадание. Синие продлевают партию."""
        return 1.5 if self.kind == BLUE else 0.0

    def contains(self, angle: float, margin: float = 0.0) -> bool:
        delta = abs((angle - self.angle + 180.0) % 360.0 - 180.0)
        return delta <= self.width / 2.0 + margin


@dataclass(frozen=True, slots=True, kw_only=True)
class LockpickObservation(Observation):
    """Полная картина поля: где стрелка и какие сектора доступны."""

    needle: float
    sectors: tuple[Sector, ...]

    def sector_at(self, angle: float | None = None, margin: float = 0.0) -> Sector | None:
        target = self.needle if angle is None else angle
        for sector in self.sectors:
            if sector.contains(target, margin):
                return sector
        return None


@dataclass(frozen=True, slots=True)
class DialGeometry:
    """Где на кадре циферблат и в каком кольце искать."""

    center: tuple[float, float]
    radius: float
    inner: int = 60
    outer: int = 160

    @property
    def band(self) -> slice:
        return slice(self.inner, self.outer)


def _edge_flatness(xs: np.ndarray, ys: np.ndarray, cx: float, cy: float, bins: int = 72) -> float:
    """Насколько внешняя граница следа похожа на окружность.

    Возвращает разброс максимального радиуса по угловым секторам: при
    верном центре граница ровная, при смещённом — гуляет.
    """
    dx, dy = xs - cx, ys - cy
    radii = np.hypot(dx, dy)
    sector = ((np.arctan2(dy, dx) + np.pi) * bins / (2 * np.pi)).astype(int) % bins
    outer = np.zeros(bins)
    np.maximum.at(outer, sector, radii)
    filled = outer[outer > 0]
    if len(filled) < bins * 0.8:
        return float("inf")   # след не покрывает круг — центр заведомо не тот
    return float(filled.std())


def _refine_center(xs: np.ndarray, ys: np.ndarray, cx: float, cy: float) -> tuple[float, float]:
    """Уточнить центр по ровности внешней границы следа.

    Центроид подвижных пикселей смещают сектора: они появляются и исчезают
    неравномерно по углам, тогда как стрелка обходит круг честно. На радиусе
    120 замеренный сдвиг в 15 пикселей давал до 7° угловой ошибки — с ширину
    самой стрелки.
    """
    best = (cx, cy)
    for span, step in ((24, 4), (5, 1)):
        best_score = _edge_flatness(xs, ys, *best)
        base_x, base_y = best
        for dx in range(-span, span + 1, step):
            for dy in range(-span, span + 1, step):
                candidate = (base_x + dx, base_y + dy)
                score = _edge_flatness(xs, ys, *candidate)
                if score < best_score:
                    best_score, best = score, candidate
    return best


def estimate_geometry(
    images: list[np.ndarray],
    *,
    threshold: float = 20.0,
    min_coverage: float = 0.45,
) -> DialGeometry:
    """Найти циферблат по тому, что на кадрах движется.

    Центр — центроид подвижных пикселей: стрелка обходит кольцо целиком, и
    её след симметричен. Дешевле и надёжнее поиска окружности Хафом на
    насыщенном фоне.

    Границы кольца определяются не по радиусам подвижных пикселей, а по
    **угловому покрытию**: стрелка за время наблюдения проходит все углы,
    поэтому на радиусах кольца движение встречается почти в каждом
    направлении. Центральный таймер тоже «шевелится» (цифры меняются), но
    занимает узкий сектор — по одним радиусам его от кольца не отличить, и
    первая версия из-за этого растянула кольцо с 60..165 до 42..215.
    """
    if len(images) < 8:
        raise ValueError("для оценки геометрии нужно хотя бы 8 кадров")
    stack = np.stack([image.astype(np.float32).mean(axis=2) for image in images])
    motion = stack.std(axis=0)
    ys, xs = np.nonzero(motion > threshold)
    if len(xs) < 100:
        raise ValueError("движения на кадрах слишком мало: это не циферблат")

    cx, cy = _refine_center(xs, ys, float(xs.mean()), float(ys.mean()))
    radii = np.hypot(xs - cx, ys - cy).astype(int)
    angles = (np.rad2deg(np.arctan2(ys - cy, xs - cx)) % 360).astype(int)

    # Покрытие считаем по секторам в 10°, а не по каждому градусу: стрелка
    # тонкая, и при редкой выборке кадров сплошного покрытия по градусам не
    # наберётся, хотя кольцо она обходит целиком.
    bins = 36
    binned = angles * bins // 360
    limit = int(radii.max()) + 1
    coverage = np.zeros(limit)
    for r in range(limit):
        here = binned[radii == r]
        coverage[r] = len(np.unique(here)) / bins if len(here) else 0.0

    ring = np.nonzero(coverage > min_coverage)[0]
    if len(ring) < 5:
        raise ValueError("кольцо не найдено: движение не охватывает все углы")

    inner, outer = int(ring.min()), int(ring.max())
    # Уточняем центр по одному только кольцу: центральный текст больше не
    # тянет центроид на себя.
    in_ring = (radii >= inner) & (radii <= outer)
    cx, cy = float(xs[in_ring].mean()), float(ys[in_ring].mean())

    return DialGeometry(
        center=(cx, cy),
        radius=float(outer + 5),
        inner=max(inner - 3, 0),
        outer=outer + 3,
    )


def _odd(window: int) -> int:
    """Ширина структурного элемента обязана быть нечётной.

    У чётного ядра якорь несимметричен, и открытие восстанавливает плато с
    одного края, но не с другого. На синем секторе это давало ложный пик на
    левом крае вдвое выше настоящего пика стрелки — детектор уверенно
    показывал край сектора вместо неё.
    """
    return max(window, 3) | 1


def _circular_tophat(profile: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Разделить профиль на узкие пики и широкие плато.

    Открытие «съедает» всё, что уже окна: остаётся плато (сектора), а
    разность даёт пики (стрелка). Профиль круговой, поэтому склеиваем края,
    иначе цель на нуле градусов разрежется пополам.
    """
    window = _odd(window)
    pad = window
    extended = np.concatenate([profile[-pad:], profile, profile[:pad]]).astype(np.float32)
    kernel = np.ones((1, window), np.uint8)
    opened = cv2.morphologyEx(extended.reshape(1, -1), cv2.MORPH_OPEN, kernel)[0]
    return (extended - opened)[pad:-pad], opened[pad:-pad]


def _circular_close(mask: np.ndarray, window: int) -> np.ndarray:
    """Заровнять узкие провалы в маске.

    Стрелка, проходя поверх сектора, закрашивает несколько градусов и режет
    его надвое: цель шириной 24° превращается в две по 11°. Замыкание —
    операция, обратная тому открытию, которым стрелка отделяется, — сшивает
    их обратно.
    """
    window = _odd(window)
    pad = window
    extended = np.concatenate([mask[-pad:], mask, mask[:pad]]).astype(np.uint8)
    kernel = np.ones((1, window), np.uint8)
    closed = cv2.morphologyEx(extended.reshape(1, -1), cv2.MORPH_CLOSE, kernel)[0]
    return closed[pad:-pad].astype(bool)


def _runs(mask: np.ndarray) -> list[np.ndarray]:
    """Связные дуги кругового профиля."""
    if not mask.any():
        return []
    if mask.all():
        return [np.arange(len(mask))]
    edges = np.diff(np.r_[mask.astype(np.int8), mask[0]])
    starts = np.nonzero(edges == 1)[0] + 1
    ends = np.nonzero(edges == -1)[0] + 1
    out = []
    for start in starts:
        end = ends[ends > start]
        stop = int(end[0]) if len(end) else int(ends[0]) + len(mask)
        out.append(np.arange(start, stop) % len(mask))
    return out


def _centroid(indices: np.ndarray, weights: np.ndarray) -> float:
    """Средний угол дуги с учётом кругового перехода через ноль."""
    radians = np.deg2rad(indices * DEG_PER_STEP)
    vector = np.sum(weights * np.exp(1j * radians))
    return float(np.rad2deg(np.angle(vector)) % 360.0)


class LockpickDetector(BaseDetector):
    """Угол стрелки и список секторов по одному кадру."""

    name = "lockpick"

    def __init__(
        self,
        geometry: DialGeometry,
        *,
        needle_window_deg: float = 13.0,
        min_sector_deg: float = 10.0,
        max_sector_deg: float = 40.0,
        min_needle_weight: float = 6.0,
        min_sector_weight: float = 8.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.geometry = geometry
        self.needle_window = max(int(needle_window_deg / DEG_PER_STEP), 3)
        self.min_sector_steps = max(int(min_sector_deg / DEG_PER_STEP), 2)
        self.max_sector_steps = max(int(max_sector_deg / DEG_PER_STEP), self.min_sector_steps + 1)
        self.min_needle_weight = min_needle_weight
        self.min_sector_weight = min_sector_weight
        self.rejected_wide = 0

    # --- распознавание ----------------------------------------------------

    def _polar_hsv(self, image: np.ndarray) -> np.ndarray:
        """Кольцо циферблата в полярных координатах, в HSV.

        Внутренний диск отрезается до перевода цветового пространства:
        считать HSV по таймеру и счёту незачем, а бюджет на кадр — 5 мс.
        """
        polar = cv2.warpPolar(
            np.ascontiguousarray(image),
            (self.geometry.outer, ANGLE_STEPS),
            self.geometry.center,
            float(self.geometry.outer),
            cv2.WARP_POLAR_LINEAR,
        )
        ring = polar[:, self.geometry.inner : self.geometry.outer]
        return cv2.cvtColor(ring, cv2.COLOR_BGR2HSV)

    def _mask(self, hsv: np.ndarray, kind: str) -> np.ndarray:
        """Маска пикселей нужного цвета.

        cv2.inRange, а не поэлементные сравнения numpy: то же самое, но
        в разы быстрее — см. FR-VIS-5a.
        """
        low, high = HUE[kind]
        return cv2.inRange(hsv, (low, MIN_SAT[kind], MIN_VAL[kind]), (high, 255, 255))

    def _count_profile(self, mask: np.ndarray) -> np.ndarray:
        """Сколько пикселей цвета на каждом угле — для поиска секторов."""
        return mask.sum(axis=1, dtype=np.float32) / 255.0

    def _bright_profile(self, hsv: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Суммарная яркость цветных пикселей на каждом угле — для стрелки.

        Счётчик пикселей стрелку на синем секторе не видит вовсе: столбец и
        так синий целиком, добавить ей нечего. А по яркости она заметна —
        ядро светится до 255 против ~180 у сектора.
        """
        value = hsv[..., 2].astype(np.float32) * (mask.astype(np.float32) / 255.0)
        return value.sum(axis=1) / 255.0

    def _detect(self, frame: Frame) -> LockpickObservation | None:
        hsv = self._polar_hsv(frame.image)

        blue_mask = self._mask(hsv, BLUE)
        gold = self._count_profile(self._mask(hsv, GOLD))
        blue = self._count_profile(blue_mask)

        peaks, _ = _circular_tophat(self._bright_profile(hsv, blue_mask), self.needle_window)
        _, blue_plateau = _circular_tophat(blue, self.needle_window)
        needle = self._find_needle(peaks)

        # Sanity-check (FR-VIS-4): нет стрелки — значит в кадре не циферблат
        # (меню, экран результата, перекрытое окно). Отдать по такому кадру
        # число значило бы подсунуть солверу правдоподобный мусор.
        if needle is None:
            return None

        sectors = self._find_sectors(blue_plateau, BLUE) + self._find_sectors(gold, GOLD)
        sectors.sort(key=lambda s: s.angle)

        return LockpickObservation(
            t=frame.t,
            confidence=float(np.clip(peaks.max() / 30.0, 0.0, 1.0)),
            values={"needle": needle, "sectors": float(len(sectors))},
            needle=needle,
            sectors=tuple(sectors),
        )

    def _find_needle(self, peaks: np.ndarray) -> float | None:
        if peaks.max() < self.min_needle_weight:
            return None
        # Берём окрестность максимума: пик узкий, но с ореолом, и центр
        # тяжести точнее одиночного argmax.
        top = int(peaks.argmax())
        half = max(self.needle_window // 2, 2)
        indices = (np.arange(top - half, top + half + 1)) % ANGLE_STEPS
        weights = peaks[indices]
        if weights.sum() <= 0:
            return None
        return _centroid(indices, weights)

    def _find_sectors(self, plateau: np.ndarray, kind: str) -> list[Sector]:
        # Замыкание до поиска дуг: стрелка, проходя поверх сектора, режет
        # его надвое, и без сшивки одна цель превращается в две узкие.
        mask = _circular_close(plateau > self.min_sector_weight, self.needle_window)
        found = []
        for indices in _runs(mask):
            if len(indices) < self.min_sector_steps:
                continue
            # Сектор шире сорока градусов — не цель, а эффект: вспышка
            # попадания и свечение расплываются по кольцу (замерено до 86°).
            # Принять такое за цель значит увести солвера в пустоту.
            if len(indices) > self.max_sector_steps:
                self.rejected_wide += 1
                continue
            found.append(
                Sector(
                    angle=_centroid(indices, plateau[indices]),
                    width=len(indices) * DEG_PER_STEP,
                    kind=kind,
                )
            )
        return found

    # --- отрисовка --------------------------------------------------------

    def annotate(self, frame: Frame, observation: Observation | None) -> np.ndarray:
        canvas = np.array(frame.image, copy=True)
        cx, cy = self.geometry.center
        cv2.circle(canvas, (int(cx), int(cy)), int(self.geometry.outer), (90, 90, 90), 1)

        if isinstance(observation, LockpickObservation):
            for sector in observation.sectors:
                colour = (0, 200, 255) if sector.kind == GOLD else (255, 170, 0)
                start = sector.angle - sector.width / 2
                cv2.ellipse(
                    canvas, (int(cx), int(cy)),
                    (self.geometry.outer - 6, self.geometry.outer - 6),
                    0, start, start + sector.width, colour, 4,
                )
            radians = np.deg2rad(observation.needle)
            tip = (int(cx + np.cos(radians) * self.geometry.outer),
                   int(cy + np.sin(radians) * self.geometry.outer))
            cv2.line(canvas, (int(cx), int(cy)), tip, (255, 255, 255), 2)

        return super().annotate(Frame(canvas, frame.t, frame.index), observation)
