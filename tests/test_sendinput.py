"""Тесты ввода (T-08).

Ни одно событие ввода наружу не уходит: боевой путь подменён (FR-TST-4).
Тест, который кликает по-настоящему, однажды кликнет не туда.
"""

from __future__ import annotations

import ctypes
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="WinAPI")

from solver.control.sendinput import (  # noqa: E402
    INPUT,
    INPUT_KEYBOARD,
    INPUT_MOUSE,
    KEYEVENTF_EXTENDEDKEY,
    KEYEVENTF_KEYUP,
    KEYEVENTF_SCANCODE,
    MOUSEEVENTF_RIGHTDOWN,
    MOUSEEVENTF_RIGHTUP,
    InputError,
    InputSender,
    scancode,
)


class FakeSender(InputSender):
    """Перехватывает отправку: наружу не уходит ничего."""

    def __init__(self, **kwargs):
        kwargs.setdefault("dry_run", False)
        kwargs.setdefault("press_ms", 0.0)
        super().__init__(**kwargs)
        self.batches: list[list[INPUT]] = []

    def _send(self, events):
        self.batches.append(list(events))

    def flat(self) -> list[INPUT]:
        return [event for batch in self.batches for event in batch]


class TestStructures:
    def test_input_size_matches_winapi(self):
        """Размер INPUT — 40 байт на x64, 28 на x86.

        Ошибка в раскладке полей (например, ULONG_PTR как 4 байта на x64)
        не проявляется отказом: SendInput читает мусор и делает не то.
        """
        expected = 40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28
        assert ctypes.sizeof(INPUT) == expected

    def test_union_is_anonymous(self):
        event = INPUT(type=INPUT_KEYBOARD)
        event.ki.wScan = 0x11
        assert event.ki.wScan == 0x11


class TestScancodes:
    def test_known_letter(self):
        assert scancode("Q") == (0x10, False)

    def test_case_and_spaces_ignored(self):
        assert scancode("  SpAcE ") == (0x39, False)

    def test_arrow_is_extended(self):
        """Без флага E0 игра получит клавишу с цифровой панели."""
        code, extended = scancode("up")
        assert extended and code == 0x48

    def test_unknown_key_lists_alternatives(self):
        with pytest.raises(InputError, match="неизвестная клавиша"):
            scancode("химера")


class TestKeyPress:
    def test_sends_scancode_not_virtual_key(self):
        """FR-INP-2: игры читают физическую позицию клавиши.

        Ввод по VK до них не доходит, но в блокноте работает — отсюда
        запутанная диагностика, если ошибиться.
        """
        sender = FakeSender()
        sender.key("d")
        down, up = sender.flat()
        assert down.type == INPUT_KEYBOARD
        assert down.ki.wVk == 0
        assert down.ki.wScan == 0x20
        assert down.ki.dwFlags & KEYEVENTF_SCANCODE
        assert not down.ki.dwFlags & KEYEVENTF_KEYUP
        assert up.ki.dwFlags & KEYEVENTF_KEYUP

    def test_down_and_up_go_in_separate_calls(self):
        """Между ними нужна пауза — значит, одним пакетом их слать нельзя."""
        sender = FakeSender()
        sender.key("space")
        assert len(sender.batches) == 2

    def test_extended_flag_is_set_for_arrows(self):
        sender = FakeSender()
        sender.key("left")
        assert sender.flat()[0].ki.dwFlags & KEYEVENTF_EXTENDEDKEY

    def test_press_delay_is_applied(self):
        """FR-INP-3: мгновенную пару down+up игры иногда глотают."""
        import time

        sender = FakeSender(press_ms=20.0)
        started = time.perf_counter()
        sender.key("q")
        assert (time.perf_counter() - started) * 1000 >= 15.0


class TestClick:
    def test_right_click_flags(self):
        sender = FakeSender()
        sender.click("right")
        down, up = sender.flat()
        assert down.type == INPUT_MOUSE
        assert down.mi.dwFlags == MOUSEEVENTF_RIGHTDOWN
        assert up.mi.dwFlags == MOUSEEVENTF_RIGHTUP

    def test_cursor_is_not_moved(self):
        """FR-INP-4: миниигры этого не требуют, а лишнее движение мыши
        в игре — заметное вмешательство.
        """
        sender = FakeSender()
        sender.click("right")
        assert all(e.mi.dx == 0 and e.mi.dy == 0 for e in sender.flat())

    def test_unknown_button_is_named(self):
        with pytest.raises(InputError, match="неизвестная кнопка"):
            FakeSender().click("средняя")

    def test_returns_press_time(self):
        sender = FakeSender()
        assert isinstance(sender.click(), float)


class TestHold:
    """Удержание ПКМ — «ускорение» в миниигре, держится всю партию."""

    def test_press_and_release_send_separate_events(self):
        sender = FakeSender()
        sender.press_button("right")
        sender.release_button("right")
        down, up = sender.flat()
        assert down.mi.dwFlags == MOUSEEVENTF_RIGHTDOWN
        assert up.mi.dwFlags == MOUSEEVENTF_RIGHTUP

    def test_context_manager_releases_on_exception(self):
        sender = FakeSender()
        with pytest.raises(RuntimeError):
            with sender.held("right"):
                raise RuntimeError("падение посреди партии")
        assert sender.flat()[-1].mi.dwFlags == MOUSEEVENTF_RIGHTUP

    def test_release_passes_even_when_blocked(self):
        """Иначе аварийная остановка оставила бы кнопку зажатой — ровно то,
        чего она должна не допускать.
        """
        sender = FakeSender(blocked_reason=lambda: "аварийная остановка")
        assert sender.press_button("right") is False
        assert sender.release_button("right") is True
        assert sender.flat()[-1].mi.dwFlags == MOUSEEVENTF_RIGHTUP

    def test_unknown_button_is_named(self):
        with pytest.raises(InputError, match="неизвестная кнопка"):
            FakeSender().press_button("средняя")


class TestDryRun:
    def test_is_the_default(self):
        """FR-INP-6: боевой режим — только явным флагом.

        Случайно запущенный настоящий ввод не должен быть следствием
        забытого аргумента.
        """
        assert InputSender().dry_run is True

    def test_sends_nothing(self):
        sender = FakeSender(dry_run=True)
        sender.click("right")
        sender.key("q")
        assert sender.batches == []
        assert sender.sent == 0

    def test_still_reports_time_and_events(self):
        """Весь путь проходится до конца — иначе dry-run ничего не проверяет."""
        events = []
        sender = FakeSender(dry_run=True, on_event=lambda kind, **kw: events.append((kind, kw)))
        assert sender.click("right") is not None
        assert events[0][0] == "click_dry"
        assert events[0][1]["button"] == "right"


class TestGuard:
    def test_blocked_input_is_not_sent(self):
        """FR-WIN-4: не в фокусе — клик уйдёт в чужое окно."""
        sender = FakeSender(blocked_reason=lambda: "окно не в фокусе")
        assert sender.click("right") is None
        assert sender.batches == []
        assert sender.blocked == 1

    def test_block_reason_is_logged_and_recorded(self, caplog):
        events = []
        sender = FakeSender(
            blocked_reason=lambda: "аварийная остановка",
            on_event=lambda kind, **kw: events.append((kind, kw)),
        )
        with caplog.at_level("WARNING"):
            sender.key("q")
        assert any("аварийная остановка" in r.message for r in caplog.records)
        assert events[0][0] == "key_blocked"
        assert events[0][1]["reason"] == "аварийная остановка"

    def test_guard_is_consulted_every_time(self):
        """Между планированием и отправкой проходит время — проверять
        состояние надо в точке отправки, а не однажды на старте.
        """
        calls = {"n": 0}

        def reason():
            calls["n"] += 1
            return None

        sender = FakeSender(blocked_reason=reason)
        sender.click()
        sender.click()
        assert calls["n"] == 2


class TestDelivery:
    def test_partial_delivery_raises(self, monkeypatch):
        """FR-INP-7: молча потерянный клик выглядит как промах детектора
        и уводит отладку не туда.
        """
        from solver.control import sendinput

        monkeypatch.setattr(sendinput.user32, "SendInput", lambda count, array, size: 0)
        with pytest.raises(InputError, match="доставил 0 из 1"):
            InputSender(dry_run=False, press_ms=0.0).click("right")

    def test_successful_delivery_counts(self, monkeypatch):
        from solver.control import sendinput

        monkeypatch.setattr(sendinput.user32, "SendInput", lambda count, array, size: count)
        sender = InputSender(dry_run=False, press_ms=0.0)
        sender.click("right")
        assert sender.sent == 1

    def test_events_carry_press_time(self, monkeypatch):
        from solver.control import sendinput

        monkeypatch.setattr(sendinput.user32, "SendInput", lambda count, array, size: count)
        events = []
        sender = InputSender(
            dry_run=False, press_ms=0.0, on_event=lambda kind, **kw: events.append((kind, kw))
        )
        pressed_at = sender.key("f")
        assert events[0][0] == "key"
        assert events[0][1]["t"] == pressed_at
        assert events[0][1]["scancode"] == 0x21
