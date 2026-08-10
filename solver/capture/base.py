"""Интерфейс захвата кадров.

Живой захват и реплей записи реализуют один и тот же Grabber. Из этого
растёт вся тестируемость проекта: детекторы и солверы не знают, откуда
кадр, и потому гоняются по файлу за секунды вместо запуска игры.

Требования: FR-CAP-1..8.
"""

from __future__ import annotations

import abc
import logging
import time
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np

from solver.config import Rect

log = logging.getLogger(__name__)


class GrabberError(Exception):
    """Захват невозможен или уже закрыт."""


class Frame(NamedTuple):
    """Кадр с временем его захвата.

    t — момент, когда кадр был *снят*, а не когда grab() вернул управление
    (FR-CAP-2). Шкала time.perf_counter(). Разница существенна: между
    съёмкой и возвратом лежит буферизация, и её джиттер, попав в оценку
    скорости, испортит предсказание — то самое, ради чего всё затевалось.
    """

    image: np.ndarray  # BGR, HxWx3, uint8
    t: float
    index: int


@runtime_checkable
class Grabber(Protocol):
    """Источник кадров: живой экран или запись."""

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) кадра."""

    def grab(self) -> Frame | None:
        """Очередной кадр либо None, если нового кадра пока нет.

        Не блокирует. None — штатный путь, не ошибка (FR-CAP-3).
        """

    def close(self) -> None:
        """Освободить ресурсы. Идемпотентно."""


class DuplicateFilter:
    """Отсев повторов картинки.

    Источник может отдавать один и тот же кадр под разными временами — так
    делает dxcam, у которого latest_frame_time отражает внутренний цикл, а
    не смену изображения. Наружу такие кадры выпускать нельзя: детектор
    впустую сожжёт бюджет, а МНК получит одинаковое измерение на разных
    временах и потянет оценку скорости к нулю.

    Сравнение стоит ~18 мкс на ROI 320x320 и ~2.1 мс на полном экране, так
    что цена целиком определяется размером области (FR-CAP-5).
    """

    def __init__(self) -> None:
        self._previous: np.ndarray | None = None
        self._skipped = 0

    @property
    def skipped(self) -> int:
        return self._skipped

    def is_duplicate(self, image: np.ndarray) -> bool:
        """Совпадает ли кадр с предыдущим принятым."""
        if self._previous is not None and np.array_equal(image, self._previous):
            self._skipped += 1
            return True
        return False

    def accept(self, image: np.ndarray) -> None:
        """Запомнить кадр как последний принятый."""
        self._previous = image


class BaseGrabber(abc.ABC):
    """Общая обвязка граберов: нумерация кадров, закрытие, контекст.

    Наследник реализует только _grab(); всё остальное одинаково у всех и
    потому не должно расходиться между реализациями.
    """

    def __init__(
        self,
        region: Rect,
        *,
        dedupe: bool = False,
        idle_sleep: float = 0.0005,
    ) -> None:
        self._region = region
        self._index = 0
        self._closed = False
        self._idle_sleep = idle_sleep
        self._filter = DuplicateFilter() if dedupe else None

        # Сравнение кадров стоит ~18 мкс на ROI 320x320 и ~2.1 мс на полном
        # экране. Первое даром, второе при 200 к/с съедает почти половину
        # ядра — но захватывать весь экран мы и не собираемся (FR-CAP-5).
        if dedupe and region.width * region.height > 1_000_000:
            log.warning(
                "ROI %dx%d великоват: отсев дубликатов обойдётся в миллисекунды "
                "на кадр. Сузьте область или передайте dedupe=False.",
                region.width, region.height,
            )

    @property
    def region(self) -> Rect:
        return self._region

    @property
    def size(self) -> tuple[int, int]:
        return self._region.size

    def grab(self) -> Frame | None:
        if self._closed:
            raise GrabberError("грабер закрыт")

        taken = self._grab()
        if taken is None:
            self._idle()
            return None

        image, t = taken
        # Повтор картинки — не новый кадр, каким бы свежим ни было время.
        if self._filter is not None:
            if self._filter.is_duplicate(image):
                self._idle()
                return None
            self._filter.accept(image)

        frame = Frame(image=image, t=t, index=self._index_for())
        # Номер растёт только на реальных кадрах: сплошная нумерация — то,
        # по чему в записи видно пропуски (FR-REC-7).
        self._index += 1
        return frame

    def _index_for(self) -> int:
        """Номер очередного кадра.

        Живой захват нумерует подряд. Реплей переопределяет: он обязан
        отдавать записанные номера, иначе пропуски, ради видимости которых
        нумерация и ведётся, на реплее затрутся (FR-RPL-3).
        """
        return self._index

    def _idle(self) -> None:
        """Уступить управление, когда отдавать нечего.

        Поток захвата dxcam — обычный Python-поток, и цикл опроса без
        единого yield отбирает у него GIL: замерено падение с 50 к/с до 11.
        Уступать обязан грабер, а не каждый вызывающий: молчаливая просадка
        частоты вчетверо неотличима от «игра сегодня тормозит» (FR-CAP-3a).
        """
        if self._idle_sleep > 0:
            time.sleep(self._idle_sleep)

    @property
    def duplicates_skipped(self) -> int:
        """Сколько повторов картинки отсеяно — для сводки прогона (FR-OBS-3)."""
        return self._filter.skipped if self._filter is not None else 0

    @abc.abstractmethod
    def _grab(self) -> tuple[np.ndarray, float] | None:
        """Кадр и время его съёмки, либо None, если нового кадра нет."""

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close()

    def _close(self) -> None:
        """Освобождение ресурсов наследника. Вызывается ровно один раз."""

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self):
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def open_grabber(kind: str, region: Rect, **kwargs: object) -> BaseGrabber:
    """Грабер по имени. Импорт ленивый: mss не нужен, когда работает dxcam."""
    if kind == "dxcam":
        from solver.capture.dxcam_grabber import DxcamGrabber

        return DxcamGrabber(region, **kwargs)  # type: ignore[arg-type]
    if kind == "mss":
        from solver.capture.mss_grabber import MssGrabber

        return MssGrabber(region, **kwargs)  # type: ignore[arg-type]
    raise GrabberError(f"неизвестный грабер: {kind!r}; доступны dxcam, mss")
