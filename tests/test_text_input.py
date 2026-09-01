"""Тесты печати текста и раскладки (T-23).

Наружу не уходит ни одного события: боевой путь подменён (FR-TST-4).

Win32 здесь тоже подменён — и не ради скорости. Настоящая раскладка зависит
от того, что сейчас выбрано в системе, поэтому тест на живом API проверял бы
состояние машины, а не код. Живая проверка делается один раз руками.
"""

from __future__ import annotations

import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="WinAPI")

from solver.control.layout import (  # noqa: E402
    ALT_SCANCODE,
    CTRL_SCANCODE,
    SHIFT_SCANCODE,
    KeyboardLayout,
    LayoutError,
)
from solver.control.sendinput import KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE  # noqa: E402
from tests.test_sendinput import FakeSender  # noqa: E402


class FakeLayout(KeyboardLayout):
    """Раскладка без обращения к Win32: две таблицы вместо двух вызовов."""

    def __init__(self, chars: dict[str, tuple[int, int]], scancodes: dict[int, int]) -> None:
        super().__init__(hkl=None)
        self.chars = chars
        self.scancodes = scancodes

    def _vk_scan(self, char: str) -> int:
        if char not in self.chars:
            return -1
        vk, modifiers = self.chars[char]
        return (modifiers << 8) | vk

    def _scancode_for_vk(self, vk: int) -> int:
        return self.scancodes.get(vk, 0)


# Русская раскладка: «ф» лежит на клавише физической «a» (0x1E) — то самое
# место, где статическая US-таблица дала бы игре латинскую «a».
RUSSIAN = FakeLayout(
    chars={"ф": (0x41, 0), "Ф": (0x41, 1), "ы": (0x53, 0), " ": (0x20, 0)},
    scancodes={0x41: 0x1E, 0x53: 0x1F, 0x20: 0x39},
)
ENGLISH = FakeLayout(
    chars={"a": (0x41, 0), "A": (0x41, 1), "x": (0x58, 0), "e": (0x45, 0)},
    scancodes={0x41: 0x1E, 0x58: 0x2D, 0x45: 0x12},
)


class TestLayout:
    def test_cyrillic_maps_to_physical_key(self):
        """«ф» уходит скан-кодом клавиши, на которой в US-раскладке «a».

        Это и есть весь смысл модуля: игре нужна физическая клавиша, а какая
        буква на ней — решает раскладка.
        """
        stroke = RUSSIAN.keystroke("ф")
        assert stroke.scancode == 0x1E
        assert not stroke.shift

    def test_shift_taken_from_modifier_mask(self):
        stroke = RUSSIAN.keystroke("Ф")
        assert stroke.scancode == 0x1E
        assert stroke.shift
        assert stroke.modifier_scancodes == (SHIFT_SCANCODE,)

    def test_modifier_order_is_ctrl_alt_shift(self):
        layout = FakeLayout(chars={"@": (0x32, 1 | 2 | 4)}, scancodes={0x32: 0x03})
        assert layout.keystroke("@").modifier_scancodes == (
            CTRL_SCANCODE,
            ALT_SCANCODE,
            SHIFT_SCANCODE,
        )

    def test_extended_prefix_recognised(self):
        layout = FakeLayout(chars={"/": (0x6F, 0)}, scancodes={0x6F: 0xE035})
        stroke = layout.keystroke("/")
        assert stroke.scancode == 0x35
        assert stroke.extended

    def test_latin_on_russian_layout_is_refused(self):
        """Главная тихая ошибка задачи: отказ вместо транслитерации.

        Без проверки «axe» ушло бы в игру как «фчу», и API отработал бы штатно.
        """
        with pytest.raises(LayoutError) as info:
            RUSSIAN.keystrokes("axe")
        assert "axe" in str(info.value)

    def test_refusal_names_the_missing_characters(self):
        with pytest.raises(LayoutError) as info:
            ENGLISH.keystrokes("axф")
        assert "ф" in str(info.value)

    def test_refusal_is_atomic(self):
        """Строка отвергается целиком, а не набирается до первой дырки."""
        sender = FakeSender()
        with pytest.raises(LayoutError):
            sender.type_text("axф", ENGLISH)
        assert sender.batches == []

    def test_vk_without_physical_key_is_refused(self):
        layout = FakeLayout(chars={"§": (0x99, 0)}, scancodes={})
        with pytest.raises(LayoutError):
            layout.keystroke("§")


def scans(sender) -> list[tuple[int, bool]]:
    """(скан-код, это отпускание) по всем отправленным событиям."""
    return [(e.ki.wScan, bool(e.ki.dwFlags & KEYEVENTF_KEYUP)) for e in sender.flat()]


def balance(sender) -> dict[int, int]:
    """Сколько раз каждая клавиша нажата минус отпущена."""
    pressed: dict[int, int] = {}
    for code, is_up in scans(sender):
        pressed[code] = pressed.get(code, 0) + (-1 if is_up else 1)
    return pressed


def blocking_after(count: int):
    """Причина блокировки, возникающая после count разрешённых нажатий."""
    allowed = [count]

    def reason() -> str | None:
        if allowed[0] > 0:
            allowed[0] -= 1
            return None
        return "F12"

    return reason


class TestTyping:
    def test_types_every_character(self):
        sender = FakeSender()
        assert sender.type_text("фы", RUSSIAN, gap_ms=0.0) == 2
        assert scans(sender) == [(0x1E, False), (0x1E, True), (0x1F, False), (0x1F, True)]

    def test_all_keys_go_as_scancodes(self):
        sender = FakeSender()
        sender.type_text("фы", RUSSIAN, gap_ms=0.0)
        assert all(e.ki.dwFlags & KEYEVENTF_SCANCODE for e in sender.flat())

    def test_shift_wraps_the_key(self):
        """Shift нажат до знака и отпущен после — иначе следующий знак уедет."""
        sender = FakeSender()
        sender.type_text("Ф", RUSSIAN, gap_ms=0.0)
        assert scans(sender) == [
            (SHIFT_SCANCODE, False),
            (0x1E, False),
            (0x1E, True),
            (SHIFT_SCANCODE, True),
        ]

    def test_no_modifier_is_left_pressed(self):
        sender = FakeSender()
        sender.type_text("Фф Ф", RUSSIAN, gap_ms=0.0)
        assert all(count == 0 for count in balance(sender).values()), balance(sender)

    def test_dry_run_sends_nothing_but_counts(self):
        sender = FakeSender(dry_run=True)
        assert sender.type_text("фы", RUSSIAN) == 2
        assert sender.batches == []

    def test_panic_interrupts_mid_word(self):
        """Аварийная остановка рвёт набор, а не ждёт конца слова."""
        sender = FakeSender(blocked_reason=blocking_after(2))
        assert sender.type_text("фыфы", RUSSIAN, gap_ms=0.0) == 2
        assert scans(sender) == [(0x1E, False), (0x1E, True), (0x1F, False), (0x1F, True)]

    def test_interrupted_word_leaves_no_pressed_key(self):
        sender = FakeSender(blocked_reason=blocking_after(1))
        sender.type_text("ФФФ", RUSSIAN, gap_ms=0.0)
        assert all(count == 0 for count in balance(sender).values()), balance(sender)

    def test_summary_event_reports_partial_typing(self):
        events: list[tuple[str, dict]] = []
        sender = FakeSender(
            blocked_reason=blocking_after(1),
            on_event=lambda kind, **detail: events.append((kind, detail)),
        )
        sender.type_text("фыф", RUSSIAN, gap_ms=0.0)
        summary = [detail for kind, detail in events if kind == "type"]
        assert summary and summary[0]["typed"] == 1 and summary[0]["total"] == 3

    def test_burst_goes_in_a_single_call(self):
        """Залп нужен перебору алфавита: по знакам проход стоит 52 мс сна,
        залпом — 0.1 мс, и тормозит уже только игра."""
        sender = FakeSender()
        assert sender.type_burst("фы", RUSSIAN) == 2
        assert len(sender.batches) == 1, "залп ушёл несколькими вызовами"
        assert scans(sender) == [(0x1E, False), (0x1E, True),
                                 (0x1F, False), (0x1F, True)]

    def test_burst_respects_the_panic_switch(self):
        """Прервать залп посреди нельзя, поэтому остановка проверяется до него."""
        sender = FakeSender(blocked_reason=lambda: "F12")
        assert sender.type_burst("фы", RUSSIAN) == 0
        assert sender.batches == []

    def test_burst_leaves_no_key_pressed(self):
        sender = FakeSender()
        sender.type_burst("Фф", RUSSIAN)
        assert all(count == 0 for count in balance(sender).values()), balance(sender)

    def test_each_character_is_logged_with_its_index(self):
        """Чтобы опечатку было видно по логу до знака (PRD Р5)."""
        events: list[tuple[str, dict]] = []
        sender = FakeSender(on_event=lambda kind, **detail: events.append((kind, detail)))
        sender.type_text("фы", RUSSIAN, gap_ms=0.0)
        chars = [(d["index"], d["char"]) for k, d in events if k == "char"]
        assert chars == [(0, "ф"), (1, "ы")]
