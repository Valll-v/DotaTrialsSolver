"""Запасной захват через mss (GDI). Для отладки и на случай отказа dxcam.

Требования: FR-CAP-1, FR-CAP-6, FR-CAP-8.
"""

from __future__ import annotations

import logging
import time

import mss
import numpy as np

from solver.capture.base import BaseGrabber
from solver.config import Rect

log = logging.getLogger(__name__)


class MssGrabber(BaseGrabber):
    """Тот же интерфейс, что у dxcam, но с худшей точностью времени.

    mss не знает, менялась ли картинка, и не сообщает, когда кадр был снят.
    Время приходится брать вокруг вызова захвата и усреднять, то есть
    погрешность равна длительности самого захвата — единицы миллисекунд
    против долей у dxcam. Для отладки годится, для оценки скорости
    движения — нет (FR-CAP-6).

    Экземпляр mss не потокобезопасен: один грабер — один поток.
    """

    def __init__(self, region: Rect, *, dedupe: bool = True, idle_sleep: float = 0.0005) -> None:
        super().__init__(region, dedupe=dedupe, idle_sleep=idle_sleep)
        self._sct = mss.MSS()  # mss.mss() устарела в 10.x
        self._box = {
            "left": region.left,
            "top": region.top,
            "width": region.width,
            "height": region.height,
        }
        log.warning(
            "грабер mss: время кадра приблизительное (погрешность ~длительность "
            "захвата). Для тайминга используйте dxcam."
        )

    def _grab(self) -> tuple[np.ndarray, float]:
        # Понятия "новый кадр" здесь нет: mss снимает экран по требованию и
        # всегда что-то возвращает. Отсюда и приблизительное время — берём
        # середину интервала съёмки. Отличить повтор от нового кадра умеет
        # только отсев в BaseGrabber, поэтому у mss он тоже включён: иначе
        # "уникальные к/с" у двух граберов значили бы разное.
        started = time.perf_counter()
        raw = self._sct.grab(self._box)
        finished = time.perf_counter()

        # mss отдаёт BGRA; альфа нам не нужна, а массив должен быть
        # непрерывным — дальше он уходит в cv2 и в запись на диск.
        image = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8)[:, :, :3])
        return image, (started + finished) / 2.0

    def _close(self) -> None:
        self._sct.close()
