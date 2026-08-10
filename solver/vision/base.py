"""Интерфейс детектора.

Детектор переводит кадр в измерение. Он не имеет состояния между кадрами
(FR-VIS-6): вся история живёт в солвере. Иначе детектор перестаёт
проверяться покадрово и воспроизводимо, и голден-тесты теряют смысл.

annotate — часть интерфейса, а не удобство (FR-VIS-1). Это требование
наблюдаемости из PRD Р5: промах должен быть объясним, а детектор, не
умеющий показать, что он увидел, отлаживается вслепую.

Требования: FR-VIS-1, FR-VIS-2, FR-VIS-5, FR-VIS-6.
"""

from __future__ import annotations

import abc
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from statistics import median
from typing import Mapping, Protocol, runtime_checkable

import numpy as np

from solver.capture.base import Frame

log = logging.getLogger(__name__)

# Бюджет на кадр (FR-VIS-5). При 95 к/с период кадра ~10 мс, так что 5 мс —
# это половина, и больше тратить нельзя: остаток нужен планировщику.
BUDGET_MS = 5.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Observation:
    """Измерение по одному кадру.

    t равно Frame.t — времени съёмки кадра, а не момента распознавания
    (FR-VIS-2, FR-CAP-2). На этих временах солвер строит оценку скорости,
    и подмена их временем обработки размыла бы её ровно настолько,
    насколько нестабильна обработка.
    """

    t: float
    confidence: float = 1.0
    values: Mapping[str, float] = field(default_factory=dict)

    def __getitem__(self, key: str) -> float:
        return self.values[key]


@runtime_checkable
class Detector(Protocol):
    """Распознаватель одного кадра."""

    name: str

    def detect(self, frame: Frame) -> Observation | None:
        """Измерение либо None, если кадр не распознан."""

    def annotate(self, frame: Frame, observation: Observation | None) -> np.ndarray:
        """Копия кадра с отрисованным результатом."""


@dataclass(slots=True)
class DetectorStats:
    """Во что обошлось распознавание — для сводки прогона (FR-OBS-3)."""

    frames: int = 0
    detected: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0

    @property
    def mean_ms(self) -> float:
        return self.total_ms / self.frames if self.frames else 0.0

    @property
    def miss_rate(self) -> float:
        return 1.0 - self.detected / self.frames if self.frames else 0.0

    def summary(self) -> str:
        return (
            f"кадров {self.frames}, распознано {self.detected} "
            f"({100 * (1 - self.miss_rate):.1f}%), "
            f"время среднее {self.mean_ms:.2f} мс, макс {self.max_ms:.2f} мс"
        )


class BaseDetector(abc.ABC):
    """Обвязка детектора: замер времени и контроль бюджета.

    Наследник реализует _detect(). Состояния между кадрами заводить нельзя
    — см. FR-VIS-6.
    """

    name = "detector"

    def __init__(self, *, budget_ms: float = BUDGET_MS, window: int = 64) -> None:
        self.budget_ms = budget_ms
        self.stats = DetectorStats()
        self._recent: deque[float] = deque(maxlen=window)
        self._budget_warned = False

    def detect(self, frame: Frame) -> Observation | None:
        started = time.perf_counter()
        observation = self._detect(frame)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        self.stats.frames += 1
        self.stats.total_ms += elapsed_ms
        self.stats.max_ms = max(self.stats.max_ms, elapsed_ms)
        if observation is not None:
            self.stats.detected += 1

        # Медиана по скользящему окну, а не средняя и не отдельный кадр.
        # Единичные выбросы даёт то холодный старт, то сборщик мусора, то
        # подгрузка страниц (замерено 25 мс при средней 0.28), и тревога на
        # них приучает себя игнорировать — настоящую деградацию пропустят
        # вместе с шумом. Средняя тоже не годится: на малой выборке её
        # определяет тот же единственный выброс. Медиана устойчива к обоим,
        # а выбросы остаются видны как max в сводке. Тот же выбор, что для
        # латентности в FR-LAT-2.
        self._recent.append(elapsed_ms)
        if not self._budget_warned and len(self._recent) == self._recent.maxlen:
            median_ms = median(self._recent)
            if median_ms > self.budget_ms:
                self._budget_warned = True
                log.warning(
                    "%s: медиана %.2f мс на кадр при бюджете %.2f мс — "
                    "не хватит на планировщик",
                    self.name, median_ms, self.budget_ms,
                )
        return observation

    @abc.abstractmethod
    def _detect(self, frame: Frame) -> Observation | None:
        """Распознать кадр. Без состояния между вызовами."""

    def annotate(self, frame: Frame, observation: Observation | None) -> np.ndarray:
        """Кадр с подписями. Наследник дорисовывает поверх, вызвав super().

        Всегда копия: кадры реплея приходят read-only из memmap, а портить
        эталон отладки нельзя даже случайно (FR-RPL-1a).
        """
        import cv2

        canvas = np.array(frame.image, copy=True)
        lines = [f"{self.name}  #{frame.index}"]
        if observation is None:
            lines.append("не распознано")
        else:
            lines.append(f"conf {observation.confidence:.2f}")
            lines.extend(f"{key} {value:.3f}" for key, value in observation.values.items())

        for row, text in enumerate(lines):
            # Тёмная подложка под светлым текстом: поверх произвольной
            # картинки иначе читается через раз.
            position = (6, 18 + row * 16)
            cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        return canvas
