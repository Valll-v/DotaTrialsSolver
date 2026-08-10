"""Аварийная остановка.

Поднимается раньше первого реального клика и никогда не позже (FR-SAF-4).
Не «потом добавим»: первая же ошибка в расчёте выльется в поток кликов, и
останавливать его будет нечем — а руки в этот момент заняты игрой.

Сработавший выключатель остаётся сработавшим: между опросами клавишу
успевают отпустить, и однократное нажатие теряться не должно.

Требования: FR-SAF-1..5.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from solver.control.hotkey import HotkeyError, HotkeyLatch

log = logging.getLogger(__name__)

PANIC_KEY = "f12"


class PanicError(Exception):
    """Работа с реальным вводом невозможна или прервана."""


class PanicSwitch:
    """Глобальная клавиша, гасящая всё.

    Проверяется в точке отправки ввода, а не только при планировании: между
    планированием и исполнением проходит время, и именно в нём обычно жмут
    аварийную клавишу.
    """

    def __init__(self, key: str = PANIC_KEY, *, on_trip: Callable[[], None] | None = None) -> None:
        self.key = key
        self._latch = HotkeyLatch(key)
        self._watcher: threading.Thread | None = None
        self._stop = threading.Event()
        self._tripped = threading.Event()
        self._reason: str | None = None
        self._armed = False
        self._callbacks: list[Callable[[], None]] = []
        if on_trip is not None:
            self._callbacks.append(on_trip)

    # --- состояние -------------------------------------------------------

    @property
    def armed(self) -> bool:
        return self._armed

    @property
    def tripped(self) -> bool:
        return self._tripped.is_set()

    def reason(self) -> str | None:
        """Почему ввод сейчас нельзя отправлять. None — можно.

        Подходит как blocked_reason для InputSender.
        """
        return self._reason if self.tripped else None

    def status(self) -> str:
        """Строка для лога и окна отладки (FR-SAF-5)."""
        if self.tripped:
            return f"ОСТАНОВЛЕНО: {self._reason}"
        return f"работает, {self.key.upper()} — аварийная остановка" if self._armed else "не взведён"

    # --- управление ------------------------------------------------------

    def on_trip(self, callback: Callable[[], None]) -> None:
        """Подписаться на срабатывание — например, чтобы снять планы."""
        self._callbacks.append(callback)

    def arm(self) -> None:
        """Поднять слушатель. Бросает PanicError, если не вышло.

        Молча продолжать без работающей клавиши нельзя: это и есть тот
        случай, ради которого она нужна.
        """
        if self._armed:
            return
        try:
            self._latch.start()
        except HotkeyError as exc:
            raise PanicError(
                f"аварийная клавиша {self.key.upper()} не поднялась ({exc}): "
                f"запуск с реальным вводом отменён"
            ) from exc

        self._stop.clear()
        self._watcher = threading.Thread(target=self._watch, name="panic-watch", daemon=True)
        self._watcher.start()
        self._armed = True
        log.info("аварийная остановка: %s", self.status())

    def disarm(self) -> None:
        self._stop.set()
        self._latch.stop()
        if self._watcher is not None:
            self._watcher.join(timeout=1.0)
            self._watcher = None
        self._armed = False

    def require_armed(self) -> None:
        """Отказать, если выключатель не поднят (FR-SAF-4)."""
        if not self._armed:
            raise PanicError(
                f"аварийная клавиша {self.key.upper()} не взведена — "
                f"режим с реальным вводом запускать нельзя"
            )
        if self.tripped:
            raise PanicError(f"аварийная остановка уже сработала: {self._reason}")

    def trip(self, reason: str | None = None) -> None:
        """Сработать. Идемпотентно: первая причина остаётся."""
        if self._tripped.is_set():
            return
        self._reason = reason or f"нажата {self.key.upper()}"
        self._tripped.set()
        log.warning("АВАРИЙНАЯ ОСТАНОВКА: %s", self._reason)
        for callback in self._callbacks:
            try:
                callback()
            except Exception:  # pragma: no cover - обработчик не должен мешать остановке
                log.exception("обработчик аварийной остановки упал")

    def reset(self) -> None:
        """Снять состояние остановки. Только осознанно, между прогонами."""
        self._tripped.clear()
        self._reason = None
        self._latch.reset()

    def check(self) -> None:
        if self.tripped:
            raise PanicError(self._reason or "аварийная остановка")

    def wait(self, timeout: float | None = None) -> bool:
        return self._tripped.wait(timeout)

    # --- внутреннее ------------------------------------------------------

    def _watch(self) -> None:
        """Переносит нажатие клавиши в состояние остановки.

        Опрос с шагом 10 мс: требование — реакция не дольше 100 мс
        (FR-SAF-3), и запас здесь на порядок.
        """
        while not self._stop.is_set():
            if self._latch.triggered:
                self.trip()
                return
            time.sleep(0.01)

    def __enter__(self) -> PanicSwitch:
        self.arm()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.disarm()
