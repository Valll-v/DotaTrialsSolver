"""Синтетический ввод через SendInput.

Свои ctypes-обёртки, а не pyautogui/pydirectinput: нужен контроль над
задержкой между нажатием и отпусканием и над тем, что уходит именно
скан-код. Обёртка — сотня строк, зависимость этого не стоит (FR-INP-1).

Клавиши шлются скан-кодами (FR-INP-2). Игры массово читают физическую
позицию клавиши, а не виртуальный код, и ввод по VK до них не доходит —
при этом в блокноте прекрасно работает, что делает диагностику запутанной.

Требования: FR-INP-1..7.
"""

from __future__ import annotations

import ctypes
import logging
import time
from contextlib import contextmanager
from ctypes import wintypes
from typing import Callable

from solver.control.layout import KeyboardLayout

log = logging.getLogger(__name__)

user32 = ctypes.WinDLL("user32", use_last_error=True)

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

# ULONG_PTR: 8 байт на x64, 4 на x86. Ошибка здесь ломает раскладку полей
# структуры, и SendInput начинает читать мусор.
ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUT_UNION)]


user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.SendInput.restype = wintypes.UINT
user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
user32.MapVirtualKeyW.restype = wintypes.UINT

_MAPVK_VK_TO_VSC = 0

# Скан-коды набора 1 (US QWERTY). Таблица статическая намеренно:
# MapVirtualKeyW переводит через текущую раскладку, а игре важна физическая
# позиция клавиши. С русской раскладкой активной динамический перевод даёт
# не ту клавишу — ошибка, которую замечаешь не сразу.
SCANCODES: dict[str, int] = {
    "escape": 0x01, "1": 0x02, "2": 0x03, "3": 0x04, "4": 0x05, "5": 0x06,
    "6": 0x07, "7": 0x08, "8": 0x09, "9": 0x0A, "0": 0x0B,
    "minus": 0x0C, "equal": 0x0D, "backspace": 0x0E, "tab": 0x0F,
    "q": 0x10, "w": 0x11, "e": 0x12, "r": 0x13, "t": 0x14, "y": 0x15,
    "u": 0x16, "i": 0x17, "o": 0x18, "p": 0x19,
    "enter": 0x1C, "ctrl": 0x1D,
    "a": 0x1E, "s": 0x1F, "d": 0x20, "f": 0x21, "g": 0x22, "h": 0x23,
    "j": 0x24, "k": 0x25, "l": 0x26,
    "shift": 0x2A,
    "z": 0x2C, "x": 0x2D, "c": 0x2E, "v": 0x2F, "b": 0x30, "n": 0x31, "m": 0x32,
    "alt": 0x38, "space": 0x39,
    "f1": 0x3B, "f2": 0x3C, "f3": 0x3D, "f4": 0x3E, "f5": 0x3F, "f6": 0x40,
    "f7": 0x41, "f8": 0x42, "f9": 0x43, "f10": 0x44, "f11": 0x57, "f12": 0x58,
}

# Клавиши, требующие префикса E0. Без флага игра получит не ту клавишу.
EXTENDED_KEYS: dict[str, int] = {
    "up": 0x48, "left": 0x4B, "right": 0x4D, "down": 0x50,
    "insert": 0x52, "delete": 0x53, "home": 0x47, "end": 0x4F,
    "pageup": 0x49, "pagedown": 0x51,
}

BUTTONS: dict[str, tuple[int, int]] = {
    "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
    "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
}


class InputError(Exception):
    """Ввод не отправлен."""


def scancode(name: str) -> tuple[int, bool]:
    """Скан-код клавиши и признак расширенной. Имя — латиницей, любой регистр."""
    key = name.strip().lower()
    if key in SCANCODES:
        return SCANCODES[key], False
    if key in EXTENDED_KEYS:
        return EXTENDED_KEYS[key], True
    raise InputError(
        f"неизвестная клавиша: {name!r}. Известны: "
        f"{', '.join(sorted(SCANCODES) + sorted(EXTENDED_KEYS))}"
    )


def _key_input(code: int, *, extended: bool, up: bool) -> INPUT:
    flags = KEYEVENTF_SCANCODE
    if extended:
        flags |= KEYEVENTF_EXTENDEDKEY
    if up:
        flags |= KEYEVENTF_KEYUP
    event = INPUT(type=INPUT_KEYBOARD)
    event.ki = KEYBDINPUT(wVk=0, wScan=code, dwFlags=flags, time=0, dwExtraInfo=0)
    return event


def _mouse_input(flag: int) -> INPUT:
    event = INPUT(type=INPUT_MOUSE)
    event.mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=flag, time=0, dwExtraInfo=0)
    return event


class InputSender:
    """Отправка синтетического ввода.

    По умолчанию в режиме dry-run (FR-INP-6): всё, что ещё не проверено на
    стенде, должно проходить весь путь до SendInput, но ничего не отправлять.
    Случайно запущенный боевой режим не должен быть следствием забытого
    аргумента.
    """

    def __init__(
        self,
        *,
        dry_run: bool = True,
        press_ms: float = 20.0,
        blocked_reason: Callable[[], str | None] | None = None,
        on_event: Callable[..., None] | None = None,
    ) -> None:
        self.dry_run = dry_run
        self.press_ms = press_ms
        self.blocked_reason = blocked_reason
        self.on_event = on_event
        self.sent = 0
        self.blocked = 0

    # --- публичные действия ---------------------------------------------

    def click(self, button: str = "right") -> float | None:
        """Клик. Возвращает время нажатия по perf_counter, либо None, если не отправлен."""
        if button not in BUTTONS:
            raise InputError(f"неизвестная кнопка: {button!r}; доступны {', '.join(BUTTONS)}")
        down, up = BUTTONS[button]
        return self._press(
            kind="click",
            detail={"button": button},
            down=[_mouse_input(down)],
            up=[_mouse_input(up)],
        )

    def press_button(self, button: str = "right") -> bool:
        """Зажать кнопку и не отпускать.

        Нужно для «ускорения» в миниигре: правая кнопка удерживается всю
        партию. Парный release_button обязателен — зажатая кнопка,
        оставленная после аварийной остановки, продолжит действовать в игре.
        """
        return self._hold(button, down=True)

    def release_button(self, button: str = "right") -> bool:
        return self._hold(button, down=False)

    @contextmanager
    def held(self, button: str = "right"):
        """Удержание на время блока, с гарантированным отпусканием."""
        self.press_button(button)
        try:
            yield
        finally:
            self.release_button(button)

    def _hold(self, button: str, *, down: bool) -> bool:
        if button not in BUTTONS:
            raise InputError(f"неизвестная кнопка: {button!r}; доступны {', '.join(BUTTONS)}")
        flags = BUTTONS[button]
        kind = "hold" if down else "release"
        reason = self.blocked_reason() if self.blocked_reason is not None else None
        # Отпускание проходит всегда: иначе аварийная остановка оставила бы
        # кнопку зажатой — ровно того, чего она должна не допускать.
        if reason is not None and down:
            self.blocked += 1
            self._emit(f"{kind}_blocked", time.perf_counter(), button=button, reason=reason)
            return False
        if self.dry_run:
            self._emit(f"{kind}_dry", time.perf_counter(), button=button)
            return True
        self._send([_mouse_input(flags[0 if down else 1])])
        self._emit(kind, time.perf_counter(), button=button)
        return True

    def type_text(self, text: str, layout: KeyboardLayout, *,
                  gap_ms: float | None = None, emit_chars: bool = True) -> int:
        """Напечатать строку. Возвращает число отправленных символов.

        Раскладка передаётся явно и не имеет умолчания: подставить свою —
        значит напечатать в игру не то, ничего при этом не заметив
        (см. `solver/control/layout.py`). Брать её надо у окна игры и перед
        каждым словом.

        `emit_chars=False` глушит событие на каждый знак: переборному режиму
        оно ни к чему, а лог оно заливает двадцатью шестью записями на проход.

        Набор прерывается посередине, если сработала аварийная остановка:
        слово длиной в десяток знаков занимает сотни миллисекунд, и ждать
        его конца — значит держать F12 незаряженным всё это время.
        Модификаторы при этом не залипают: down и up каждого знака уходят
        одной парой, и прерванный знак не отправляется вовсе.
        """
        strokes = layout.keystrokes(text)   # отказ на всю строку сразу
        gap = self.press_ms if gap_ms is None else gap_ms
        typed = 0
        for index, stroke in enumerate(strokes):
            modifiers = stroke.modifier_scancodes
            down = [_key_input(code, extended=False, up=False) for code in modifiers]
            down.append(_key_input(stroke.scancode, extended=stroke.extended, up=False))
            up = [_key_input(stroke.scancode, extended=stroke.extended, up=True)]
            up.extend(_key_input(code, extended=False, up=True) for code in reversed(modifiers))

            sent_at = self._press(
                kind="char",
                detail={"char": stroke.char, "scancode": stroke.scancode,
                        "shift": stroke.shift, "index": index},
                down=down,
                up=up,
                emit=emit_chars,
            )
            if sent_at is None:
                log.warning("набор %r прерван на знаке %d из %d", text, index, len(strokes))
                break
            typed += 1
            if gap > 0 and index + 1 < len(strokes) and not self.dry_run:
                time.sleep(gap / 1000.0)

        self._emit("type", time.perf_counter(), text=text, typed=typed, total=len(strokes))
        return typed

    def key(self, name: str) -> float | None:
        """Нажатие клавиши скан-кодом (FR-INP-2)."""
        code, extended = scancode(name)
        return self._press(
            kind="key",
            detail={"key": name.lower(), "scancode": code},
            down=[_key_input(code, extended=extended, up=False)],
            up=[_key_input(code, extended=extended, up=True)],
        )

    def key_down(self, name: str) -> bool:
        """Зажать клавишу и не отпускать.

        Нужно для тележки «Сапожного сноса»: она едет, пока клавиша нажата.
        Парный key_up обязателен — зажатая клавиша, оставленная после
        аварийной остановки, продолжит уводить тележку в стену.
        """
        return self._hold_key(name, down=True)

    def key_up(self, name: str) -> bool:
        return self._hold_key(name, down=False)

    def _hold_key(self, name: str, *, down: bool) -> bool:
        code, extended = scancode(name)
        kind = "key_hold" if down else "key_release"
        reason = self.blocked_reason() if self.blocked_reason is not None else None
        # Отпускание проходит всегда: иначе аварийная остановка оставила бы
        # клавишу зажатой — ровно того, чего она должна не допускать.
        if reason is not None and down:
            self.blocked += 1
            self._emit(f"{kind}_blocked", time.perf_counter(), key=name, reason=reason)
            return False
        if self.dry_run:
            self._emit(f"{kind}_dry", time.perf_counter(), key=name)
            return True
        self._send([_key_input(code, extended=extended, up=not down)])
        self._emit(kind, time.perf_counter(), key=name)
        return True

    def type_burst(self, text: str, layout: KeyboardLayout) -> int:
        """Отправить всю строку **одним** вызовом SendInput.

        `type_text` шлёт каждый знак отдельно и спит между нажатием и
        отпусканием: так надо, когда важно, чтобы игра успела разглядеть
        каждое нажатие. Для перебора алфавита это чистые накладные расходы —
        26 знаков стоят 52 мс, из которых почти всё сон.

        Здесь все нажатия и отпускания складываются в один массив и уходят
        разом. Windows кладёт их в очередь ввода в том же порядке, так что
        игра увидит ту же последовательность, только вся она окажется в
        очереди за один такт.

        Прервать такой залп посреди нельзя — но он и длится доли миллисекунды,
        поэтому аварийная остановка проверяется перед ним, а не внутри.
        """
        strokes = layout.keystrokes(text)
        reason = self.blocked_reason() if self.blocked_reason is not None else None
        if reason is not None:
            self.blocked += 1
            self._emit("burst_blocked", time.perf_counter(), text=text, reason=reason)
            return 0

        events: list[INPUT] = []
        for stroke in strokes:
            modifiers = stroke.modifier_scancodes
            events.extend(_key_input(code, extended=False, up=False) for code in modifiers)
            events.append(_key_input(stroke.scancode, extended=stroke.extended, up=False))
            events.append(_key_input(stroke.scancode, extended=stroke.extended, up=True))
            events.extend(_key_input(code, extended=False, up=True)
                          for code in reversed(modifiers))

        sent_at = time.perf_counter()
        if self.dry_run:
            self._emit("burst_dry", sent_at, text=text, keys=len(events))
            return len(strokes)
        self._send(events)
        self.sent += len(strokes)
        self._emit("burst", sent_at, text=text, keys=len(events))
        return len(strokes)

    # --- внутреннее ------------------------------------------------------

    def _press(self, *, kind: str, detail: dict, down: list[INPUT], up: list[INPUT],
               emit: bool = True) -> float | None:
        reason = self.blocked_reason() if self.blocked_reason is not None else None
        if reason is not None:
            self.blocked += 1
            log.warning("ввод не отправлен (%s): %s", kind, reason)
            self._emit(f"{kind}_blocked", time.perf_counter(), reason=reason, **detail)
            return None

        # Время нажатия — вот что имеет значение: отпускание игру не
        # интересует, а планировщик целится именно в down.
        pressed_at = time.perf_counter()
        if self.dry_run:
            if emit:
                self._emit(f"{kind}_dry", pressed_at, **detail)
            return pressed_at

        self._send(down)
        # Мгновенную пару down+up игры иногда глотают (FR-INP-3).
        if self.press_ms > 0:
            time.sleep(self.press_ms / 1000.0)
        self._send(up)

        self.sent += 1
        if emit:
            self._emit(kind, pressed_at, **detail)
        return pressed_at

    def _send(self, events: list[INPUT]) -> None:
        """Собственно SendInput. Отдельный метод — точка подмены в тестах."""
        count = len(events)
        array = (INPUT * count)(*events)
        delivered = user32.SendInput(count, array, ctypes.sizeof(INPUT))
        # Молча потерянный клик выглядит как промах детектора и уводит
        # отладку не туда (FR-INP-7).
        if delivered != count:
            raise InputError(
                f"SendInput доставил {delivered} из {count} событий "
                f"(код {ctypes.get_last_error()}). Возможно, целевое окно "
                f"запущено с более высокими правами."
            )

    def _emit(self, kind: str, t: float, **detail) -> None:
        if self.on_event is not None:
            self.on_event(kind, t=t, **detail)
