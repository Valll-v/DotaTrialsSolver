"""Тесты аварийной остановки (T-09).

Настоящая F12 здесь не нажимается: проверяется поведение выключателя и его
связка с отправкой ввода. Реакция на живое нажатие меряется на стенде.
"""

from __future__ import annotations

import sys
import threading
import time

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="WinAPI")

from solver.control.panic import PanicError, PanicSwitch  # noqa: E402
from solver.control.sendinput import InputSender  # noqa: E402


class TestState:
    def test_starts_not_armed_and_not_tripped(self):
        switch = PanicSwitch()
        assert not switch.armed and not switch.tripped
        assert switch.reason() is None

    def test_trip_sets_reason(self):
        switch = PanicSwitch()
        switch.trip("руками")
        assert switch.tripped
        assert switch.reason() == "руками"

    def test_trip_is_idempotent_and_keeps_first_reason(self):
        """Вторая причина не должна затирать первую: важна та, что сработала."""
        switch = PanicSwitch()
        switch.trip("первая")
        switch.trip("вторая")
        assert switch.reason() == "первая"

    def test_default_reason_names_the_key(self):
        switch = PanicSwitch("f12")
        switch.trip()
        assert "F12" in switch.reason()

    def test_reset_clears(self):
        switch = PanicSwitch()
        switch.trip()
        switch.reset()
        assert not switch.tripped and switch.reason() is None

    def test_check_raises_when_tripped(self):
        switch = PanicSwitch()
        switch.check()  # не должно бросать
        switch.trip("стоп")
        with pytest.raises(PanicError, match="стоп"):
            switch.check()

    def test_status_is_readable_in_every_state(self):
        switch = PanicSwitch()
        assert "не взведён" in switch.status()
        switch.trip("стоп")
        assert "ОСТАНОВЛЕНО" in switch.status()


class TestCallbacks:
    def test_callbacks_run_on_trip(self):
        """Планировщик подписывается сюда, чтобы снять запланированное."""
        called = []
        switch = PanicSwitch(on_trip=lambda: called.append("ctor"))
        switch.on_trip(lambda: called.append("later"))
        switch.trip()
        assert called == ["ctor", "later"]

    def test_callbacks_run_once(self):
        called = []
        switch = PanicSwitch(on_trip=lambda: called.append(1))
        switch.trip()
        switch.trip()
        assert len(called) == 1

    def test_failing_callback_does_not_block_the_stop(self, caplog):
        """Остановка обязана состояться, даже если подписчик упал."""
        order = []

        def explode():
            order.append("explode")
            raise RuntimeError("подписчик сломался")

        switch = PanicSwitch(on_trip=explode)
        switch.on_trip(lambda: order.append("second"))
        with caplog.at_level("ERROR"):
            switch.trip()
        assert switch.tripped
        assert order == ["explode", "second"]


class TestArmingRequirement:
    def test_unarmed_switch_refuses_real_input_mode(self):
        """FR-SAF-4: без работающей клавиши боевой режим не запускается.

        Иначе первая же ошибка в расчёте выльется в поток кликов, который
        нечем прервать.
        """
        with pytest.raises(PanicError, match="не взведена"):
            PanicSwitch().require_armed()

    def test_already_tripped_switch_refuses_start(self):
        switch = PanicSwitch()
        switch.arm()
        try:
            switch.trip("остановлено ранее")
            with pytest.raises(PanicError, match="уже сработала"):
                switch.require_armed()
        finally:
            switch.disarm()

    def test_armed_switch_allows_start(self):
        switch = PanicSwitch()
        switch.arm()
        try:
            switch.require_armed()
            assert switch.armed
        finally:
            switch.disarm()

    def test_arm_is_idempotent(self):
        switch = PanicSwitch()
        switch.arm()
        switch.arm()
        try:
            assert switch.armed
        finally:
            switch.disarm()


class TestInputIntegration:
    """Связка с отправкой: выключатель — источник blocked_reason."""

    def test_input_is_blocked_after_trip(self):
        switch = PanicSwitch()
        sender = InputSender(dry_run=False, press_ms=0.0, blocked_reason=switch.reason)
        switch.trip("стоп")
        assert sender.click("right") is None
        assert sender.blocked == 1
        assert sender.sent == 0

    def test_input_flows_before_trip(self, monkeypatch):
        from solver.control import sendinput

        monkeypatch.setattr(sendinput.user32, "SendInput", lambda count, array, size: count)
        switch = PanicSwitch()
        sender = InputSender(dry_run=False, press_ms=0.0, blocked_reason=switch.reason)
        assert sender.click("right") is not None
        assert sender.sent == 1

    def test_trip_between_planning_and_sending_is_caught(self, monkeypatch):
        """Проверять состояние надо в точке отправки.

        Между планированием и исполнением проходит время, и именно в нём
        обычно жмут аварийную клавишу.
        """
        from solver.control import sendinput

        monkeypatch.setattr(sendinput.user32, "SendInput", lambda count, array, size: count)
        switch = PanicSwitch()
        sender = InputSender(dry_run=False, press_ms=0.0, blocked_reason=switch.reason)
        sender.click("right")  # планирование было раньше — прошло
        switch.trip("нажали F12")
        assert sender.click("right") is None

    def test_dry_run_is_also_blocked(self):
        """Остановка значит остановку, а не «только боевой режим»."""
        switch = PanicSwitch()
        switch.trip()
        sender = InputSender(dry_run=True, blocked_reason=switch.reason)
        assert sender.click("right") is None


class TestReaction:
    def test_trip_is_visible_to_another_thread_at_once(self):
        """Ставится threading.Event, а не флаг: ждущий поток просыпается
        немедленно, без опроса.
        """
        switch = PanicSwitch()
        seen = threading.Event()

        def waiter():
            if switch.wait(timeout=2.0):
                seen.set()

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        time.sleep(0.05)
        started = time.perf_counter()
        switch.trip()
        thread.join(timeout=2.0)
        assert seen.is_set()
        assert (time.perf_counter() - started) * 1000 < 100.0

    def test_latch_keeps_the_press(self):
        """Между опросами клавишу успевают отпустить — нажатие теряться
        не должно, поэтому защёлка, а не событие.
        """
        switch = PanicSwitch()
        switch.trip()
        for _ in range(5):
            assert switch.tripped
