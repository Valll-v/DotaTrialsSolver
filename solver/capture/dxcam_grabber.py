"""Захват через Desktop Duplication (dxcam). Основная реализация.

Требования: FR-CAP-2..5, FR-CAP-7, FR-CAP-8.
"""

from __future__ import annotations

import logging

import dxcam
import numpy as np

from solver.capture.base import BaseGrabber, GrabberError
from solver.capture.window import primary_monitor_rect
from solver.config import Rect

log = logging.getLogger(__name__)


class DxcamGrabber(BaseGrabber):
    """Потоковый захват области экрана.

    Работает в режиме start()/get_latest_frame: он единственный даёт
    настоящее время съёмки кадра. Проверка на новый кадр неблокирующая —
    сравнением latest_frame_time, а не вызовом блокирующего забора.

    Захватывается ОБЛАСТЬ ЭКРАНА, а не окно: если целевое окно уйдёт с
    переднего плана, в кадр попадёт перекрывшее его приложение, молча и без
    ошибок (FR-WIN-6). Захвата по handle окна dxcam не даёт ни на dxgi, ни
    на winrt, так что следить за фокусом — обязанность вызывающего.
    """

    def __init__(
        self,
        region: Rect,
        *,
        target_fps: int = 0,
        device_idx: int = 0,
        output_idx: int | None = None,
        backend: str = "dxgi",
        idle_sleep: float = 0.0005,
        dedupe: bool = True,
    ) -> None:
        monitor = primary_monitor_rect()
        clamped = region.clamped_to(monitor)
        if clamped != region:
            log.warning(
                "регион %s выходит за пределы монитора %s, прижат к %s",
                region.region, monitor.region, clamped.region,
            )
        super().__init__(clamped, dedupe=dedupe, idle_sleep=idle_sleep)

        # dxcam.create — синглтон по (device, output, backend): повторный
        # вызов вернёт ту же камеру, и region в нём не переприменится.
        # Поэтому регион задаём в start(), а камеру честно освобождаем.
        self._camera = dxcam.create(
            device_idx=device_idx,
            output_idx=output_idx,
            output_color="BGR",
            backend=backend,
        )
        self._camera.start(region=self.region.region, target_fps=target_fps, video_mode=False)
        self._last_ts: float | None = None

    def _grab(self) -> tuple[np.ndarray, float] | None:
        # Дешёвая неблокирующая проверка: нового кадра нет, если время
        # последнего не изменилось. DXGI не производит кадр, пока картинка
        # не менялась, поэтому None здесь — норма, а не сбой (FR-CAP-3).
        ts = self._camera.latest_frame_time
        if ts is None or ts == self._last_ts:
            return None

        taken = self._camera.get_latest_frame_view(with_timestamp=True)
        if taken is None:
            return None
        view, actual_ts = taken
        if view is None:
            return None

        self._last_ts = actual_ts

        # view смотрит во внутренний буфер и переживёт нас недолго: кадр
        # уходит наружу — в запись, в детектор, — поэтому копируем.
        # Отсев повторов делает BaseGrabber: latest_frame_time отражает
        # внутренний цикл dxcam, а не смену картинки, и на 60 Гц замерено
        # 205 кадров в секунду, из них 70% побайтно те же самые.
        return np.array(view, copy=True), float(actual_ts)

    def _close(self) -> None:
        try:
            self._camera.stop()
        finally:
            self._camera.release()

    def frame_age(self, t: float, now: float) -> float:
        """Возраст кадра в миллисекундах: сколько он пролежал до получения."""
        return (now - t) * 1000.0


def available_outputs() -> str:
    """Список мониторов — для диагностики при неверном output_idx."""
    try:
        return dxcam.output_info()
    except Exception as exc:  # pragma: no cover - зависит от драйвера
        raise GrabberError(f"не удалось получить список мониторов: {exc}") from exc
