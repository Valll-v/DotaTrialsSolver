"""Тесты планировщика (T-10).

Времена короткие (десятки миллисекунд), поэтому тесты быстрые и при этом
проверяют настоящее поведение, а не имитацию.
"""

from __future__ import annotations

import sys
import threading
import time

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="WinAPI")

from solver.control.panic import PanicSwitch  # noqa: E402
from solver.control.scheduler import ActionScheduler, TimerResolution  # noqa: E402


def soon(ms: float) -> float:
    return time.perf_counter() + ms / 1000.0


class Recorder:
    def __init__(self) -> None:
        self.times: list[float] = []
        self.done = threading.Event()

    def __call__(self) -> None:
        self.times.append(time.perf_counter())
        self.done.set()


class TestTimerResolution:
    def test_begin_and_end_are_paired(self):
        timer = TimerResolution(1)
        assert not timer.active
        timer.begin()
        assert timer.active
        timer.end()
        assert not timer.active

    def test_end_without_begin_is_safe(self):
        TimerResolution(1).end()

    def test_double_begin_does_not_double_count(self):
        """Таймер глобальный: лишний begin без end насорил бы всей системе."""
        timer = TimerResolution(1)
        timer.begin()
        timer.begin()
        timer.end()
        assert not timer.active

    def test_context_manager_releases_on_exception(self):
        timer = TimerResolution(1)
        with pytest.raises(RuntimeError):
            with timer:
                assert timer.active
                raise RuntimeError("падение внутри")
        assert not timer.active


class TestFiring:
    def test_executes_close_to_the_planned_moment(self):
        recorder = Recorder()
        with ActionScheduler() as scheduler:
            target = soon(30)
            scheduler.fire_at(target, recorder)
            assert recorder.done.wait(1.0)
        error_ms = abs(recorder.times[0] - target) * 1000
        assert error_ms < 5.0, f"ошибка {error_ms:.2f} мс"

    def test_multiple_actions_run_in_time_order(self):
        order: list[str] = []
        done = threading.Event()
        with ActionScheduler() as scheduler:
            scheduler.fire_at(soon(60), lambda: (order.append("c"), done.set()))
            scheduler.fire_at(soon(20), lambda: order.append("a"))
            scheduler.fire_at(soon(40), lambda: order.append("b"))
            assert done.wait(1.0)
        assert order == ["a", "b", "c"]

    def test_earlier_action_added_later_wakes_the_thread(self):
        """Поток спит на условной переменной, а не на sleep: иначе новое
        более раннее действие ждало бы конца чужого сна.
        """
        recorder = Recorder()
        with ActionScheduler() as scheduler:
            scheduler.fire_at(soon(400), lambda: None)
            time.sleep(0.02)
            target = soon(30)
            scheduler.fire_at(target, recorder)
            assert recorder.done.wait(1.0)
        assert abs(recorder.times[0] - target) * 1000 < 5.0

    def test_stats_record_execution_error(self):
        recorder = Recorder()
        with ActionScheduler() as scheduler:
            scheduler.fire_at(soon(20), recorder)
            recorder.done.wait(1.0)
            time.sleep(0.02)
            assert scheduler.stats.fired == 1
            assert scheduler.stats.errors_ms
            assert "ошибка исполнения" in scheduler.stats.summary()

    def test_failing_action_does_not_kill_the_thread(self):
        """Упавшее действие не должно уносить с собой весь планировщик."""
        recorder = Recorder()
        with ActionScheduler() as scheduler:
            scheduler.fire_at(soon(15), lambda: (_ for _ in ()).throw(RuntimeError("бум")))
            scheduler.fire_at(soon(40), recorder)
            assert recorder.done.wait(1.0)


class TestCancellation:
    def test_cancelled_action_does_not_run(self):
        ran = threading.Event()
        with ActionScheduler() as scheduler:
            planned = scheduler.fire_at(soon(40), ran.set)
            assert scheduler.cancel(planned)
            assert not ran.wait(0.15)
        assert scheduler.stats.cancelled == 1
        assert scheduler.stats.fired == 0

    def test_cancel_twice_counts_once(self):
        with ActionScheduler() as scheduler:
            planned = scheduler.fire_at(soon(200), lambda: None)
            assert scheduler.cancel(planned)
            assert not scheduler.cancel(planned)
        assert scheduler.stats.cancelled == 1

    def test_cancel_all_clears_the_queue(self):
        with ActionScheduler() as scheduler:
            for _ in range(3):
                scheduler.fire_at(soon(300), lambda: None)
            assert scheduler.pending == 3
            assert scheduler.cancel_all() == 3
            assert scheduler.pending == 0

    def test_cancellation_during_busy_wait_is_honoured(self):
        """Отмена в последние миллисекунды обязана успеть: именно тогда
        прогноз чаще всего и устаревает.
        """
        ran = threading.Event()
        with ActionScheduler(busy_window=0.050) as scheduler:
            planned = scheduler.fire_at(soon(45), ran.set)
            time.sleep(0.02)  # поток уже в активном ожидании
            scheduler.cancel(planned)
            assert not ran.wait(0.15)


class TestOverdue:
    def test_late_action_is_dropped_not_caught_up(self):
        """FR-SCH-6: опоздавший клик попадает в случайную фазу и портит
        статистику вместо того, чтобы честно показать пропуск.
        """
        ran = threading.Event()
        with ActionScheduler(max_late=0.005) as scheduler:
            scheduler.fire_at(time.perf_counter() - 0.100, ran.set)
            assert not ran.wait(0.2)
        assert scheduler.stats.dropped_late == 1
        assert scheduler.stats.fired == 0

    def test_slightly_late_action_still_runs(self):
        recorder = Recorder()
        with ActionScheduler(max_late=0.200) as scheduler:
            scheduler.fire_at(time.perf_counter() - 0.050, recorder)
            assert recorder.done.wait(0.5)
        assert scheduler.stats.fired == 1


class TestPanicIntegration:
    def test_blocked_action_is_not_executed(self):
        ran = threading.Event()
        switch = PanicSwitch()
        with ActionScheduler(blocked_reason=switch.reason) as scheduler:
            scheduler.fire_at(soon(40), ran.set)
            switch.trip("нажали F12")
            assert not ran.wait(0.2)
        assert scheduler.stats.dropped_blocked == 1

    def test_state_is_checked_at_execution_not_at_planning(self):
        """Между планированием и исполнением проходит время — проверять
        надо в точке исполнения.
        """
        ran = threading.Event()
        switch = PanicSwitch()
        with ActionScheduler(blocked_reason=switch.reason) as scheduler:
            scheduler.fire_at(soon(60), ran.set)  # на момент планирования всё в порядке
            time.sleep(0.02)
            switch.trip("нажали F12")
            assert not ran.wait(0.2)

    def test_panic_can_cancel_everything(self):
        """S7 в части планировщика: остановка снимает запланированное."""
        ran = threading.Event()
        switch = PanicSwitch()
        with ActionScheduler(blocked_reason=switch.reason) as scheduler:
            switch.on_trip(scheduler.cancel_all)
            scheduler.fire_at(soon(80), ran.set)
            switch.trip()
            time.sleep(0.02)
            assert scheduler.pending == 0
            assert not ran.wait(0.15)


class TestLifecycle:
    def test_timer_resolution_is_released_on_stop(self):
        scheduler = ActionScheduler()
        scheduler.start()
        assert scheduler._timer.active
        scheduler.stop()
        assert not scheduler._timer.active

    def test_timer_released_even_if_thread_join_fails(self, monkeypatch):
        """timeEndPeriod в finally: системный таймер глобальный, оставить
        его в 1 мс — насорить всей ОС.
        """
        scheduler = ActionScheduler()
        scheduler.start()

        def explode(timeout=None):
            raise RuntimeError("поток не отвечает")

        monkeypatch.setattr(scheduler._thread, "join", explode)
        with pytest.raises(RuntimeError):
            scheduler.stop()
        assert not scheduler._timer.active

    def test_start_is_idempotent(self):
        with ActionScheduler() as scheduler:
            scheduler.start()
            scheduler.start()
        assert scheduler._thread is None

    def test_thread_priority_is_actually_raised(self):
        """Регрессия: без argtypes ctypes считал HANDLE 32-битным,
        псевдо-handle текущего потока усекался, и SetThreadPriority молча
        не срабатывал. Та же ошибка, что ловится тестом на размер INPUT.
        """
        assert ActionScheduler()._raise_priority()

    def test_busy_wait_is_bounded(self):
        """Ошибка в расчёте не должна сжечь ядро."""
        scheduler = ActionScheduler(max_busy=0.010, busy_window=10.0)
        started = time.perf_counter()
        scheduler._busy_wait_until(time.perf_counter() + 10.0)
        assert time.perf_counter() - started < 0.1


class TestEvents:
    def test_fired_event_carries_planned_and_actual(self):
        events = []
        recorder = Recorder()
        with ActionScheduler(on_event=lambda kind, **kw: events.append((kind, kw))) as scheduler:
            target = soon(20)
            scheduler.fire_at(target, recorder, tag="click")
            recorder.done.wait(1.0)
            time.sleep(0.02)
        kinds = [k for k, _ in events]
        assert "schedule_fired" in kinds
        payload = next(kw for k, kw in events if k == "schedule_fired")
        assert payload["tag"] == "click"
        assert payload["t"] == pytest.approx(target)
        assert abs(payload["error_ms"]) < 5.0
