"""Раскладка клавиатуры: символ → физическая клавиша.

Игре уходит **скан-код физической клавиши** (FR-INP-2), а какой символ из
этого получится — решает раскладка, активная в потоке целевого окна. Для
игровых действий это не имеет значения: пробел лежит на одном месте в любой
раскладке, и статической таблицы `SCANCODES` достаточно. Для набора текста
всё наоборот — важен символ, а клавиша под ним переезжает.

Отсюда единственное правило этого модуля: **скан-код для символа спрашивается
у раскладки, а не берётся из таблицы**. Иначе при активной русской раскладке
слово «axe» уйдёт в игру как «фчу», и ни одна функция об этом не сообщит —
API отработает штатно.

Перевод идёт через Win32 в два шага:

1. `VkKeyScanExW(ch, hkl)` — виртуальный код и маска модификаторов;
2. `MapVirtualKeyExW(vk, MAPVK_VK_TO_VSC_EX, hkl)` — скан-код физической
   клавиши, в старшем байте префикс расширенной (0xE0).

Требования: FR-INP-1, FR-INP-2.
"""

from __future__ import annotations

import ctypes
import logging
from ctypes import wintypes
from dataclasses import dataclass

log = logging.getLogger(__name__)

# Скан-коды модификаторов. Левые: игре безразлично, какой из пары, а левые
# есть на всех клавиатурах.
SHIFT_SCANCODE = 0x2A
CTRL_SCANCODE = 0x1D
ALT_SCANCODE = 0x38

MAPVK_VK_TO_VSC_EX = 4

# Разряды маски модификаторов в старшем байте VkKeyScanExW.
_SHIFT_BIT = 1
_CTRL_BIT = 2
_ALT_BIT = 4


class LayoutError(Exception):
    """Символ не набирается в текущей раскладке."""


@dataclass(frozen=True, slots=True)
class Keystroke:
    """Одно нажатие: клавиша и модификаторы к ней."""

    char: str
    scancode: int
    extended: bool = False
    shift: bool = False
    ctrl: bool = False
    alt: bool = False

    @property
    def modifier_scancodes(self) -> tuple[int, ...]:
        codes: list[int] = []
        if self.ctrl:
            codes.append(CTRL_SCANCODE)
        if self.alt:
            codes.append(ALT_SCANCODE)
        if self.shift:
            codes.append(SHIFT_SCANCODE)
        return tuple(codes)


def _user32() -> ctypes.WinDLL:
    """user32 с объявленными сигнатурами.

    argtypes обязательны: без них ctypes сам решает, как передать HKL, и на
    x64 обрезает указатель до 32 бит. Ошибка молчаливая — функция вернёт
    результат для чужой раскладки. Этот проект уже ловил такое на
    SetThreadPriority.
    """
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.VkKeyScanExW.argtypes = [wintypes.WCHAR, wintypes.HKL]
    user32.VkKeyScanExW.restype = ctypes.c_short
    user32.MapVirtualKeyExW.argtypes = [wintypes.UINT, wintypes.UINT, wintypes.HKL]
    user32.MapVirtualKeyExW.restype = wintypes.UINT
    user32.GetKeyboardLayout.argtypes = [wintypes.DWORD]
    user32.GetKeyboardLayout.restype = wintypes.HKL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, wintypes.LPDWORD]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    return user32


class KeyboardLayout:
    """Раскладка, в которой считаются скан-коды.

    `hkl` берётся у потока целевого окна, а не у своего: раскладка —
    свойство потока, и у Dota она своя. `None` означает «раскладка вызывающего
    потока» и годится только для тестов и отладки.

    Запрашивать раскладку надо **перед каждым словом**, а не однажды при
    старте: человек может переключить её на ходу (Alt+Shift), и закешированный
    HKL молча начнёт давать не те клавиши.
    """

    def __init__(self, hkl: int | None = None) -> None:
        self.hkl = hkl

    # --- точки подмены в тестах -----------------------------------------

    def _vk_scan(self, char: str) -> int:
        """VkKeyScanExW: виртуальный код и модификаторы, либо -1."""
        return int(_user32().VkKeyScanExW(char, self.hkl))

    def _scancode_for_vk(self, vk: int) -> int:
        """MapVirtualKeyExW: скан-код, 0 если клавиши нет."""
        return int(_user32().MapVirtualKeyExW(vk, MAPVK_VK_TO_VSC_EX, self.hkl))

    # --- перевод ---------------------------------------------------------

    def keystroke(self, char: str) -> Keystroke:
        """Нажатие для символа. LayoutError, если в этой раскладке его нет."""
        if len(char) != 1:
            raise ValueError(f"ожидался один символ, получено {char!r}")

        scan = self._vk_scan(char)
        if scan == -1:
            raise LayoutError(
                f"символ {char!r} не набирается в активной раскладке. "
                f"Похоже, раскладка не та: кириллица требует русской, "
                f"латиница — английской."
            )

        vk = scan & 0xFF
        modifiers = (scan >> 8) & 0xFF
        code = self._scancode_for_vk(vk)
        if not code:
            raise LayoutError(f"для символа {char!r} нет физической клавиши (vk={vk:#x})")

        return Keystroke(
            char=char,
            scancode=code & 0xFF,
            extended=(code >> 8) == 0xE0,
            shift=bool(modifiers & _SHIFT_BIT),
            ctrl=bool(modifiers & _CTRL_BIT),
            alt=bool(modifiers & _ALT_BIT),
        )

    def keystrokes(self, text: str) -> list[Keystroke]:
        """Нажатия для всей строки.

        Отказ — на всю строку целиком, а не посимвольно: набранное наполовину
        слово в этой игре стоит столько же, сколько ненабранное, но при этом
        выглядит как работающий код.
        """
        result: list[Keystroke] = []
        missing: list[str] = []
        for char in text:
            try:
                result.append(self.keystroke(char))
            except LayoutError:
                missing.append(char)
        if missing:
            raise LayoutError(
                f"не набираются в активной раскладке: {''.join(missing)!r} "
                f"(строка {text!r})"
            )
        return result


def layout_for_window(hwnd: int | None) -> KeyboardLayout:
    """Раскладка потока, которому принадлежит окно.

    Раскладка своего процесса к делу не относится: символ получит игра, а не
    мы. hwnd=None даёт раскладку вызывающего потока — это отладочный путь.
    """
    user32 = _user32()
    thread_id = 0
    if hwnd:
        thread_id = user32.GetWindowThreadProcessId(hwnd, None)
        if not thread_id:
            log.warning("не удалось узнать поток окна %s, беру свою раскладку", hwnd)
    return KeyboardLayout(user32.GetKeyboardLayout(thread_id))
