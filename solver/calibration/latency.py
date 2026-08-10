"""Калибровка сквозной задержки стенда.

Измеряется вся цепочка одним числом: отправка ввода -> обработка в игре ->
отрисовка -> композиция -> захват. Раскладывать по звеньям не надо (FR-LAT-6):
снаружи это недостоверно, а компенсируется всё равно сумма.

Процедура: отправить ввод в известный момент, писать кадры, найти первый, на
котором область изменилась выше шумового порога. Разность и есть D.

Требования: FR-LAT-1..6.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from statistics import median
from typing import Callable

import numpy as np

from solver.capture.base import BaseGrabber, Frame
from solver.config import LATENCY_MAD_WARN_MS, LatencyModel

log = logging.getLogger(__name__)

# Пиксель считается изменившимся, если хотя бы один канал отличается сильнее.
PIXEL_DELTA = 25

# Во сколько раз порог должен превышать наблюдаемый фоновый шум.
NOISE_MARGIN = 3.0

# Нижняя граница порога: доля пикселей, ниже которой сработает любой шорох.
MIN_THRESHOLD = 0.002


class CalibrationError(Exception):
    """Калибровку не удалось выполнить."""


@dataclass(frozen=True, slots=True)
class LatencySample:
    sent_at: float
    changed_at: float

    @property
    def delay_ms(self) -> float:
        return (self.changed_at - self.sent_at) * 1000.0


def changed_fraction(before: np.ndarray, after: np.ndarray) -> float:
    """Доля пикселей, изменившихся заметнее шума.

    Именно доля, а не абсолютная разность (FR-LAT-3): абсолютная реагирует
    на любую анимацию фона, и D окажется заниженной — измеренной по чужому
    движению, а не по нашему вводу.
    """
    diff = np.abs(before.astype(np.int16) - after.astype(np.int16)).max(axis=2)
    return float((diff > PIXEL_DELTA).mean())


def measure_noise(
    grabber: BaseGrabber,
    seconds: float = 1.0,
    *,
    horizon: float = 0.060,
) -> float:
    """Порог срабатывания по наблюдаемому фону.

    Возвращает долю изменившихся пикселей, выше которой изменение можно
    считать ответом на ввод, а не фоновой анимацией.

    Эталон обновляется каждые horizon секунд — на том же горизонте, на
    котором потом ищется отклик. Один эталон на всё окно измерял бы не шум,
    а накопленный дрейф сцены: в этой миниигре стрелка за секунду обходит
    треть круга, и «шум» выходил 14% вместо доли процента.
    """
    baseline: np.ndarray | None = None
    started = 0.0
    worst = 0.0
    seen = False
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        frame = grabber.grab()
        if frame is None:
            continue
        seen = True
        if baseline is None or frame.t - started > horizon:
            baseline = np.array(frame.image, copy=True)
            started = frame.t
            continue
        worst = max(worst, changed_fraction(baseline, frame.image))
    if not seen:
        raise CalibrationError("не получено ни одного кадра для оценки шума")
    return max(worst * NOISE_MARGIN, MIN_THRESHOLD)


def measure_once(
    grabber: BaseGrabber,
    action: Callable[[], float | None],
    *,
    threshold: float,
    timeout: float = 1.0,
) -> LatencySample | None:
    """Один замер: снять эталон, дёрнуть игру, дождаться изменения.

    action возвращает момент отправки по perf_counter, либо None, если
    отправка не состоялась.
    """
    # Ожидание эталона обязательно ограничено: замолчавший грабер (окно
    # свернули, захват отвалился) иначе подвесил бы калибровку навсегда.
    baseline: np.ndarray | None = None
    baseline_deadline = time.perf_counter() + timeout
    while baseline is None:
        if time.perf_counter() > baseline_deadline:
            raise CalibrationError(
                f"эталонный кадр не получен за {timeout:.1f} с — захват молчит"
            )
        frame = grabber.grab()
        if frame is not None:
            baseline = np.array(frame.image, copy=True)

    sent_at = action()
    if sent_at is None:
        return None

    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        frame = grabber.grab()
        if frame is None:
            continue
        # Кадры, снятые до отправки, к делу не относятся: сразу после
        # старта камеры в буфере лежит кадр возрастом до 90 мс.
        if frame.t <= sent_at:
            continue
        if changed_fraction(baseline, frame.image) > threshold:
            return LatencySample(sent_at=sent_at, changed_at=frame.t)
    return None


def summarize(samples: list[LatencySample]) -> tuple[float, float]:
    """Медиана и MAD в миллисекундах.

    Медиана и MAD, а не среднее и сигма (FR-LAT-2): распределение с
    выбросами, и одна залипшая итерация утащила бы среднее.
    """
    delays = sorted(s.delay_ms for s in samples)
    centre = median(delays)
    spread = median([abs(d - centre) for d in delays])
    return centre, spread


def calibrate_latency(
    grabber: BaseGrabber,
    action: Callable[[], float | None],
    *,
    samples: int = 20,
    settle: float = 0.35,
    threshold: float | None = None,
    noise_seconds: float = 1.0,
    timeout: float = 1.0,
    on_sample: Callable[[int, LatencySample | None], None] | None = None,
) -> LatencyModel:
    """Измерить сквозную задержку. Не менее 20 повторов (FR-LAT-2)."""
    if threshold is None:
        threshold = measure_noise(grabber, noise_seconds)
        log.info("порог изменения кадра: %.4f доли пикселей", threshold)

    collected: list[LatencySample] = []
    for attempt in range(samples):
        sample = measure_once(grabber, action, threshold=threshold, timeout=timeout)
        if on_sample is not None:
            on_sample(attempt, sample)
        if sample is not None:
            collected.append(sample)
        # Дать игре вернуться в исходное состояние перед следующим замером.
        if settle:
            time.sleep(settle)

    if len(collected) < 3:
        raise CalibrationError(
            f"получено {len(collected)} замеров из {samples}: реакция не обнаружена. "
            f"Убедитесь, что действие даёт видимое изменение в выбранной области."
        )
    if len(collected) < samples // 2:
        log.warning("удалось измерить лишь %d из %d попыток", len(collected), samples)

    centre, spread = summarize(collected)
    model = LatencyModel.now(median_ms=centre, mad_ms=spread, samples=len(collected))

    # Разброс важнее самой задержки: её мы компенсируем, а разброс —
    # нет (FR-LAT-5).
    if not model.is_reliable:
        log.warning(
            "разброс задержки MAD=%.1f мс превышает %.0f мс: попадание в узкое окно ненадёжно",
            spread, LATENCY_MAD_WARN_MS,
        )
    return model
