"""Выполнение действия в заданный момент.

Ради этого модуля существует весь остальной тайминг: компенсация задержки
работает ровно настолько точно, насколько точен планировщик.

Требования: FR-SCH-1..7.
"""

from __future__ import annotations

import ctypes
import heapq
import itertools
import logging
import threading
import time
from collections import deque
from ctypes import wintypes
from dataclasses import dataclass, field
from statistics import median
from typing import Callable

log = logging.getLogger(__name__)

# Порог перехода со сна на активное ожидание. Сон на Windows даже с
# разрешением 1 мс промахивается на доли миллисекунды, поэтому последний
# отрезок дожидаемся вручную.
BUSY_WINDOW_S = 0.002

# Верхняя граница активного ожидания. Ошибка в расчёте не должна сжечь ядро.
MAX_BUSY_S = 0.050

# Насколько действие может опоздать и всё ещё быть выполненным.
MAX_LATE_S = 0.005

_THREAD_PRIORITY_TIME_CRITICAL = 15


class TimerResolution:
    """Разрешение системного таймера через timeBeginPeriod/timeEndPeriod.

    Без него Windows спит квантами 15.6 мс — больше, чем всё окно попадания,
    и вся компенсация задержки становится бессмысленной (FR-SCH-2).

    Парность обязательна: таймер глобальный, и оставить его в 1 мс после
    выхода — насорить всей системе.
    """

    def __init__(self, milliseconds: int = 1) -> None:
        self.milliseconds = milliseconds
        self._active = False
        try:
            self._winmm = ctypes.WinDLL("winmm")
        except OSError:  # pragma: no cover - не Windows
            self._winmm = None

    @property
    def active(self) -> bool:
        return self._active

    def begin(self) -> bool:
        if self._active or self._winmm is None:
            return self._active
        if self._winmm.timeBeginPeriod(self.milliseconds) != 0:
            log.warning("не удалось выставить разрешение таймера %d мс", self.milliseconds)
            return False
        self._active = True
        return True

    def end(self) -> None:
        if not self._active or self._winmm is None:
            return
        self._winmm.timeEndPeriod(self.milliseconds)
        self._active = False

    def __enter__(self) -> TimerResolution:
        self.begin()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.end()


@dataclass(slots=True)
class Planned:
    """Запланированное действие."""

    id: int
    at: float
    action: Callable[[], None]
    tag: str = ""
    cancelled: bool = False

    def __lt__(self, other: Planned) -> bool:
        return self.at < other.at


@dataclass(slots=True)
class SchedulerStats:
    """Во что обошёлся планировщик — для сводки прогона (FR-OBS-3)."""

    fired: int = 0
    cancelled: int = 0
    dropped_late: int = 0
    dropped_blocked: int = 0
    errors_ms: deque[float] = field(default_factory=lambda: deque(maxlen=512))

    def summary(self) -> str:
        if not self.errors_ms:
            return (
                f"выполнено {self.fired}, отменено {self.cancelled}, "
                f"просрочено {self.dropped_late}, заблокировано {self.dropped_blocked}"
            )
        ordered = sorted(self.errors_ms)
        p99 = ordered[max(int(len(ordered) * 0.99) - 1, 0)]
        return (
            f"выполнено {self.fired}, отменено {self.cancelled}, "
            f"просрочено {self.dropped_late}, заблокировано {self.dropped_blocked}; "
            f"ошибка исполнения: медиана {median(ordered):.3f} мс, p99 {p99:.3f} мс, "
            f"макс {ordered[-1]:.3f} мс"
        )


class ActionScheduler:
    """Очередь действий, выполняемых в заданные моменты perf_counter.

    Отдельный поток с повышенным приоритетом; ожидание двухфазное — сон до
    последних двух миллисекунд, затем активное ожидание.
    """

    def __init__(
        self,
        *,
        blocked_reason: Callable[[], str | None] | None = None,
        busy_window: float = BUSY_WINDOW_S,
        max_busy: float = MAX_BUSY_S,
        max_late: float = MAX_LATE_S,
        on_event: Callable[..., None] | None = None,
        raise_priority: bool = True,
    ) -> None:
        self.blocked_reason = blocked_reason
        self.busy_window = busy_window
        self.max_busy = max_busy
        self.max_late = max_late
        self.on_event = on_event
        self.raise_priority = raise_priority
        self.stats = SchedulerStats()

        self._timer = TimerResolution(1)
        self._queue: list[Planned] = []
        self._ids = itertools.count(1)
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # --- жизненный цикл ---------------------------------------------------

    def start(self) -> None:
        """Поднять поток исполнения. Идемпотентно."""
        if self._thread is not None:
            return
        self._timer.begin()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Остановить поток и обязательно вернуть разрешение таймера.

        timeEndPeriod вызывается при любом пути выхода — включая исключение
        и Ctrl+C, — иначе системный таймер останется в 1 мс.
        """
        try:
            self._stop.set()
            with self._condition:
                self._condition.notify_all()
            if self._thread is not None:
                self._thread.join(timeout=2.0)
                self._thread = None
        finally:
            self._timer.end()

    def __enter__(self) -> ActionScheduler:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    # --- планирование -----------------------------------------------------

    def fire_at(self, at: float, action: Callable[[], None], *, tag: str = "") -> Planned:
        """Выполнить action в момент at по шкале perf_counter."""
        planned = Planned(id=next(self._ids), at=at, action=action, tag=tag)
        with self._condition:
            heapq.heappush(self._queue, planned)
            self._condition.notify_all()
        return planned

    def cancel(self, planned: Planned) -> bool:
        """Снять запланированное, пока оно не выполнено (FR-SCH-5).

        Динамика меняется, прогноз устаревает — и план должен сниматься.
        """
        with self._condition:
            if planned.cancelled:
                return False
            planned.cancelled = True
            self.stats.cancelled += 1
            self._condition.notify_all()
        return True

    def cancel_all(self) -> int:
        """Снять всё. Подписывается на аварийную остановку."""
        with self._condition:
            count = 0
            for planned in self._queue:
                if not planned.cancelled:
                    planned.cancelled = True
                    count += 1
            self.stats.cancelled += count
            self._condition.notify_all()
        return count

    @property
    def pending(self) -> int:
        with self._condition:
            return sum(1 for p in self._queue if not p.cancelled)

    # --- исполнение -------------------------------------------------------

    def _run(self) -> None:
        if self.raise_priority:
            self._raise_priority()
        while not self._stop.is_set():
            planned = self._take_next()
            if planned is None:
                continue
            self._execute(planned)

    def _take_next(self) -> Planned | None:
        """Дождаться ближайшего действия. None — надо перепроверить очередь."""
        with self._condition:
            while self._queue and self._queue[0].cancelled:
                heapq.heappop(self._queue)
            if not self._queue:
                self._condition.wait(timeout=0.1)
                return None

            planned = self._queue[0]
            remaining = planned.at - time.perf_counter()
            if remaining > self.busy_window:
                # Спим на условной переменной, а не на sleep: новое, более
                # раннее действие обязано разбудить поток немедленно.
                self._condition.wait(timeout=remaining - self.busy_window)
                return None
            heapq.heappop(self._queue)
        return planned

    def _execute(self, planned: Planned) -> None:
        self._busy_wait_until(planned.at)

        now = time.perf_counter()
        error_ms = (now - planned.at) * 1000.0

        if planned.cancelled:
            return
        if self._stop.is_set():
            self._emit("dropped_stopped", planned, error_ms)
            return

        # Просроченное отбрасывается, а не навёрстывается (FR-SCH-6):
        # опоздавший клик попадает в случайную фазу и портит статистику,
        # вместо того чтобы честно показать пропуск.
        if now - planned.at > self.max_late:
            self.stats.dropped_late += 1
            log.warning(
                "действие %s просрочено на %.1f мс — отброшено", planned.tag or planned.id, error_ms
            )
            self._emit("dropped_late", planned, error_ms)
            return

        # Состояние проверяется здесь, а не при планировании: между
        # планированием и исполнением проходит время, и именно в нём обычно
        # жмут аварийную клавишу.
        reason = self.blocked_reason() if self.blocked_reason is not None else None
        if reason is not None:
            self.stats.dropped_blocked += 1
            log.warning("действие %s не выполнено: %s", planned.tag or planned.id, reason)
            self._emit("dropped_blocked", planned, error_ms, reason=reason)
            return

        try:
            planned.action()
        except Exception:
            log.exception("действие %s упало", planned.tag or planned.id)
        finally:
            self.stats.fired += 1
            self.stats.errors_ms.append(error_ms)
            # Фактический момент рядом с запланированным (FR-SCH-7): иначе
            # ошибку планировщика не отделить от ошибки предсказания.
            self._emit("fired", planned, error_ms)

    def _busy_wait_until(self, at: float) -> None:
        """Активное ожидание последних миллисекунд.

        Ограничено сверху: ошибка в расчёте не должна сжечь ядро. Состояние
        остановки проверяется в цикле, чтобы аварийная клавиша срабатывала
        и здесь тоже.
        """
        limit = time.perf_counter() + self.max_busy
        while True:
            now = time.perf_counter()
            if now >= at or now >= limit or self._stop.is_set():
                return

    def _raise_priority(self) -> bool:
        """Поднять приоритет потока исполнения (FR-SCH-4).

        argtypes/restype обязательны: без них ctypes считает HANDLE
        32-битным, псевдо-handle текущего потока усекается, и вызов молча
        не срабатывает — ровно та же ошибка, что ловится тестом на размер
        структуры INPUT в T-08.
        """
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentThread.restype = wintypes.HANDLE
            kernel32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
            kernel32.SetThreadPriority.restype = wintypes.BOOL
            if not kernel32.SetThreadPriority(
                kernel32.GetCurrentThread(), _THREAD_PRIORITY_TIME_CRITICAL
            ):
                log.warning(
                    "не удалось повысить приоритет потока планировщика (код %d)",
                    ctypes.get_last_error(),
                )
                return False
            return True
        except OSError:  # pragma: no cover - не Windows
            return False

    def _emit(self, kind: str, planned: Planned, error_ms: float, **detail) -> None:
        if self.on_event is not None:
            self.on_event(
                f"schedule_{kind}",
                t=planned.at,
                tag=planned.tag,
                error_ms=round(error_ms, 3),
                **detail,
            )
