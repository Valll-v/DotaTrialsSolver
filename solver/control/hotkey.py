"""Глобальная защёлка на клавишу.

Общая основа для остановки записи (T-04) и аварийной остановки солвера
(T-09): и там, и там нужна клавиша, которую слышно, даже когда фокус в
игре, и которая, сработав, остаётся взведённой.
"""

from __future__ import annotations

import logging
import threading

log = logging.getLogger(__name__)


class HotkeyError(Exception):
    """Слушатель клавиатуры не поднялся."""


class HotkeyLatch:
    """Одноразовая защёлка: нажали — взвелась и такой осталась.

    Именно защёлка, а не событие: между опросами вызывающего клавишу могли
    отпустить, и однократное нажатие не должно потеряться.
    """

    def __init__(self, key: str = "f10") -> None:
        self.key_name = key.lower()
        self._triggered = threading.Event()
        self._listener = None

    @property
    def triggered(self) -> bool:
        return self._triggered.is_set()

    def reset(self) -> None:
        self._triggered.clear()

    def wait(self, timeout: float | None = None) -> bool:
        return self._triggered.wait(timeout)

    def start(self) -> None:
        """Поднять слушатель. Бросает HotkeyError, если не вышло.

        Молча продолжать без работающей клавиши нельзя: для аварийной
        остановки это означало бы поток кликов, который нечем прервать
        (FR-SAF-4).
        """
        if self._listener is not None:
            return
        try:
            from pynput import keyboard
        except Exception as exc:  # pragma: no cover - зависит от окружения
            raise HotkeyError(f"pynput недоступен: {exc}") from exc

        target = getattr(keyboard.Key, self.key_name, None)
        if target is None:
            raise HotkeyError(f"неизвестная клавиша: {self.key_name!r}")

        def on_press(pressed: object) -> None:
            if pressed == target:
                self._triggered.set()
                log.info("нажата %s", self.key_name.upper())

        try:
            self._listener = keyboard.Listener(on_press=on_press)
            self._listener.start()
        except Exception as exc:  # pragma: no cover - зависит от окружения
            self._listener = None
            raise HotkeyError(f"не удалось поднять слушатель клавиатуры: {exc}") from exc

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def __enter__(self) -> HotkeyLatch:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
