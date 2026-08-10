"""Окно отладки.

Живёт в отдельном потоке и не участвует в принятии решений (FR-OBS-2):
show() только кладёт кадр в ячейку и возвращается, а рисует поток. Если он
не поспевает, кадры теряются — и это правильное поведение: отставание
показа не должно стоить ни микросекунды тому, ради чего всё считается.

cv2.imshow вынесен за подменяемый renderer, чтобы поведение окна
проверялось тестами без GUI.

Требования: FR-OBS-1, FR-OBS-2.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

Renderer = Callable[[str, np.ndarray], None]


def _cv2_renderer(title: str, image: np.ndarray) -> None:
    import cv2

    cv2.imshow(title, image)
    cv2.waitKey(1)


class DebugView:
    """Показ последнего кадра с частотой не выше max_fps."""

    def __init__(
        self,
        title: str = "solver debug",
        *,
        max_fps: float = 30.0,
        enabled: bool = True,
        renderer: Renderer | None = None,
    ) -> None:
        self.title = title
        self.enabled = enabled
        self.max_fps = max_fps
        self._renderer = renderer or _cv2_renderer
        self._lock = threading.Lock()
        self._pending: np.ndarray | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.shown = 0
        self.dropped = 0

    def start(self) -> None:
        """Поднять поток показа. Идемпотентно."""
        if not self.enabled or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="debug-view", daemon=True)
        self._thread.start()

    def show(self, image: np.ndarray) -> None:
        """Отдать кадр на показ. Не блокирует и не копирует.

        Кадр, не успевший отрисоваться, затирается новым: показ обязан
        отставать, а не задерживать.
        """
        if not self.enabled:
            return
        with self._lock:
            if self._pending is not None:
                self.dropped += 1
            self._pending = image

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.enabled:
            self._destroy()

    def _take(self) -> np.ndarray | None:
        with self._lock:
            image, self._pending = self._pending, None
            return image

    def _loop(self) -> None:
        period = 1.0 / self.max_fps if self.max_fps > 0 else 0.0
        while not self._stop.is_set():
            image = self._take()
            if image is None:
                time.sleep(period or 0.005)
                continue
            try:
                self._renderer(self.title, image)
            except Exception as exc:  # pragma: no cover - зависит от сборки cv2
                # Отсутствие GUI не должно ронять прогон: окно отладки —
                # удобство, а не часть работы.
                log.warning("окно отладки отключено: %s", exc)
                self.enabled = False
                return
            self.shown += 1
            if period:
                time.sleep(period)

    def _destroy(self) -> None:
        try:
            import cv2

            cv2.destroyWindow(self.title)
        except Exception:  # pragma: no cover - окна могло и не быть
            pass

    def __enter__(self) -> DebugView:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
