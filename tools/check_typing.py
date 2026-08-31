"""Сквозная проверка печати: символ → скан-код → SendInput → текст в поле (T-23).

Юнит-тесты проверяют перевод символа в скан-код, но не то, что из этого
получится **на другом конце**. А получиться может ровно не то: скан-код
физической клавиши превращается в символ уже раскладкой того потока, чьё окно
в фокусе. Ошибка тихая — API отработает штатно и напечатает не то слово.

Поэтому здесь настоящий SendInput в настоящее текстовое поле с чтением
обратно.

Две цели:

* `--probe` (по умолчанию) — своё окно на Tk. Проверяется весь путь, кроме
  приёма ввода самой Dota: раскладка переключается программно, поэтому обе
  проверяются за один запуск, а набранное читается обратно и сверяется.
* `--window dota2.exe` — печать в игру. Читать обратно нечего, поэтому
  сверяет глазами человек; это и есть последний пункт T-23, требующий стенда.

Запуск:
    check_typing.py                       # самопроверка на своём окне
    check_typing.py --sweep               # плюс поиск минимальной паузы
    check_typing.py --window dota2.exe --text рошан
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from solver.capture.window import ensure_dpi_awareness
from solver.config import WindowSpec
from solver.capture.window import find_window
from solver.control.layout import KeyboardLayout, LayoutError, layout_for_window
from solver.control.sendinput import InputSender

# Пары «раскладка → слово, которое в ней набирается». Слова из словаря Dota:
# ровно то, что предстоит печатать в «Атаке автоматонов».
PROBES: dict[str, tuple[str, ...]] = {
    "ru": ("рошан", "Рошан"),
    "en": ("roshan", "Roshan"),
}

# Паузы down/up для перебора, от заведомо надёжной к заведомо рискованной.
SWEEP_MS = (20.0, 10.0, 5.0, 2.0, 1.0, 0.0)


def user32() -> ctypes.WinDLL:
    lib = ctypes.WinDLL("user32", use_last_error=True)
    lib.GetForegroundWindow.restype = wintypes.HWND
    lib.GetWindowThreadProcessId.argtypes = [wintypes.HWND, wintypes.LPDWORD]
    lib.GetWindowThreadProcessId.restype = wintypes.DWORD
    lib.GetKeyboardLayoutList.argtypes = [ctypes.c_int, ctypes.POINTER(wintypes.HKL)]
    lib.GetKeyboardLayoutList.restype = ctypes.c_int
    lib.ActivateKeyboardLayout.argtypes = [wintypes.HKL, wintypes.UINT]
    lib.ActivateKeyboardLayout.restype = wintypes.HKL
    lib.SetForegroundWindow.argtypes = [wintypes.HWND]
    lib.SetForegroundWindow.restype = wintypes.BOOL
    return lib


def installed_layouts() -> list[int]:
    """HKL всех раскладок, установленных в системе."""
    lib = user32()
    count = lib.GetKeyboardLayoutList(0, None)
    buffer = (wintypes.HKL * count)()
    lib.GetKeyboardLayoutList(count, buffer)
    return [int(h) for h in buffer if h]


def language_of(hkl: int) -> str:
    """Двухбуквенный код языка раскладки: младшее слово HKL — LANGID."""
    primary = (hkl & 0xFF)
    return {0x09: "en", 0x19: "ru"}.get(primary, f"lang{primary:#x}")


def force_foreground(hwnd: int, attempts: int = 5) -> bool:
    """Вывести окно на передний план и забрать фокус.

    Просто `SetForegroundWindow` Windows не даёт: право переводить фокус есть
    только у процесса, которому он уже принадлежит. Штатный обход — на время
    прицепить свою очередь ввода к очереди текущего переднего окна
    (`AttachThreadInput`), тогда система считает нас тем же «владельцем».

    Отказ здесь не беда, а страховка: если фокус забрать не удалось, проверка
    остановится, не напечатав ни знака в чужое окно.
    """
    lib = user32()
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD
    lib.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    lib.AttachThreadInput.restype = wintypes.BOOL
    lib.BringWindowToTop.argtypes = [wintypes.HWND]

    for _ in range(attempts):
        current = lib.GetForegroundWindow()
        if current == hwnd:
            return True
        our_tid = kernel32.GetCurrentThreadId()
        other_tid = lib.GetWindowThreadProcessId(current, None) if current else 0
        attached = bool(other_tid) and other_tid != our_tid and bool(
            lib.AttachThreadInput(other_tid, our_tid, True)
        )
        try:
            lib.BringWindowToTop(hwnd)
            lib.SetForegroundWindow(hwnd)
        finally:
            if attached:
                lib.AttachThreadInput(other_tid, our_tid, False)
        time.sleep(0.15)
    return lib.GetForegroundWindow() == hwnd


def foreground_is_ours() -> bool:
    """Наше ли окно на переднем плане.

    Проверять обязательно: SendInput шлёт в фокус, а не в окно. Уехавший
    фокус означает, что проверочное слово уйдёт в чужое приложение.
    """
    lib = user32()
    hwnd = lib.GetForegroundWindow()
    if not hwnd:
        return False
    pid = wintypes.DWORD()
    lib.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value == os.getpid()


MAPVK_VSC_TO_VK_EX = 3
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12


def char_from_keystroke(stroke, hkl: int) -> str:
    """Что система сделает из этого скан-кода в этой раскладке.

    `ToUnicodeEx` — та самая функция, которой Windows превращает нажатие в
    символ для окна. Прогон «символ → скан-код → символ» через неё замыкает
    круг: наш перевод сверяется не с нашей же таблицей, а с системной.

    Фокус для этого не нужен и наружу не уходит ни одного нажатия.
    """
    lib = user32()
    lib.MapVirtualKeyExW.argtypes = [wintypes.UINT, wintypes.UINT, wintypes.HKL]
    lib.MapVirtualKeyExW.restype = wintypes.UINT
    lib.ToUnicodeEx.argtypes = [
        wintypes.UINT, wintypes.UINT, ctypes.POINTER(ctypes.c_ubyte),
        wintypes.LPWSTR, ctypes.c_int, wintypes.UINT, wintypes.HKL,
    ]
    lib.ToUnicodeEx.restype = ctypes.c_int

    scancode = stroke.scancode | (0xE000 if stroke.extended else 0)
    vk = lib.MapVirtualKeyExW(scancode, MAPVK_VSC_TO_VK_EX, hkl)

    state = (ctypes.c_ubyte * 256)()
    if stroke.shift:
        state[VK_SHIFT] = 0x80
    if stroke.ctrl:
        state[VK_CONTROL] = 0x80
    if stroke.alt:
        state[VK_MENU] = 0x80

    buffer = ctypes.create_unicode_buffer(8)
    written = lib.ToUnicodeEx(vk, scancode, state, buffer, len(buffer), 0, hkl)
    return buffer[0] if written > 0 else ""


def run_roundtrip() -> int:
    """Сверить перевод символов с системным, без фокуса и без нажатий."""
    layouts = {language_of(h): h for h in installed_layouts()}
    print("раскладки в системе:", ", ".join(
        f"{name} ({hkl:#010x})" for name, hkl in layouts.items()))
    failures = 0

    for language, words in PROBES.items():
        hkl = layouts.get(language)
        if hkl is None:
            print(f"\n[{language}] раскладка не установлена — пропуск")
            continue
        layout = KeyboardLayout(hkl)
        print(f"\n[{language}] {hkl:#010x}")
        for word in words:
            strokes = layout.keystrokes(word)
            back = "".join(char_from_keystroke(s, hkl) for s in strokes)
            ok = back == word
            failures += not ok
            codes = " ".join(
                f"{s.scancode:#04x}{'+Shift' if s.shift else ''}" for s in strokes)
            print(f"  {'OK ' if ok else 'НЕТ'} {word!r} → [{codes}] → {back!r}")

        other = "roshan" if language == "ru" else "рошан"
        try:
            layout.keystrokes(other)
        except LayoutError:
            print(f"  OK  {other!r} отвергнуто как ненабираемое в этой раскладке")
        else:
            failures += 1
            print(f"  НЕТ {other!r} прошло, хотя набрано быть не может")

    print("\nитог:", "перевод совпал с системным" if not failures
          else f"{failures} расхождений")
    return 1 if failures else 0


class Probe:
    """Окно с текстовым полем: принимает ввод и отдаёт набранное обратно."""

    def __init__(self) -> None:
        import tkinter as tk

        self.root = tk.Tk()
        self.root.title("DotaTrialsSolver — проверка печати (T-23)")
        self.root.geometry("560x120+240+240")
        self.root.attributes("-topmost", True)
        self.var = tk.StringVar()
        entry = tk.Entry(self.root, textvariable=self.var, font=("Consolas", 20), width=34)
        entry.pack(padx=16, pady=(20, 6))
        tk.Label(self.root, text="не трогай клавиатуру, пока идёт проверка").pack()
        entry.focus_force()
        self.root.update()
        self.root.focus_force()
        hwnd = int(self.root.winfo_id())
        if not force_foreground(hwnd):
            # Фокус фоновому процессу Windows не отдаёт, и это правильно.
            # Тогда его отдаёт человек — просто кликнув по окну.
            print("кликни по проверочному окну, жду фокус 20 с...", flush=True)
            deadline = time.perf_counter() + 20.0
            while time.perf_counter() < deadline and not foreground_is_ours():
                self.pump(0.1)
            if not foreground_is_ours():
                self.close()
                raise RuntimeError(
                    "фокус так и не пришёл в проверочное окно. "
                    "Ничего не напечатано."
                )
        self.pump(0.4)

    def pump(self, seconds: float = 0.15) -> None:
        """Дать Tk разобрать очередь сообщений."""
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            self.root.update()
            time.sleep(0.005)

    def clear(self) -> None:
        self.var.set("")
        self.pump(0.05)

    def text(self) -> str:
        self.pump(0.2)
        return self.var.get()

    def close(self) -> None:
        self.root.destroy()


def type_and_read(probe: Probe, sender: InputSender, word: str,
                  layout: KeyboardLayout, press_ms: float) -> tuple[str, float]:
    """Напечатать слово в проверочное поле; вернуть прочитанное и время набора."""
    probe.clear()
    if not foreground_is_ours():
        raise RuntimeError("фокус ушёл из проверочного окна — проверка отменена")
    sender.press_ms = press_ms
    started = time.perf_counter()
    sender.type_text(word, layout, gap_ms=press_ms)
    elapsed = (time.perf_counter() - started) * 1000.0
    return probe.text(), elapsed


def run_probe(sweep: bool) -> int:
    lib = user32()
    layouts = installed_layouts()
    by_language = {language_of(h): h for h in layouts}
    print("раскладки в системе:", ", ".join(
        f"{language_of(h)} ({h:#010x})" for h in layouts))

    probe = Probe()
    sender = InputSender(dry_run=False, press_ms=20.0)
    failures = 0
    try:
        for language, words in PROBES.items():
            hkl = by_language.get(language)
            if hkl is None:
                print(f"\n[{language}] раскладка не установлена — пропуск")
                continue
            lib.ActivateKeyboardLayout(hkl, 0)
            probe.pump(0.2)
            layout = layout_for_window(int(probe.root.winfo_id()))
            print(f"\n[{language}] активна {layout.hkl:#010x}")
            for word in words:
                got, elapsed = type_and_read(probe, sender, word, layout, 20.0)
                ok = got == word
                failures += not ok
                print(f"  {'OK ' if ok else 'НЕТ'} ожидал {word!r}, "
                      f"получил {got!r} ({elapsed:.0f} мс)")

            # Слово чужого алфавита обязано быть отвергнуто, а не набрано
            # приблизительно: это и есть защита от «axe» → «фчу».
            other = "roshan" if language == "ru" else "рошан"
            try:
                layout.keystrokes(other)
            except LayoutError:
                print(f"  OK  {other!r} отвергнуто как ненабираемое")
            else:
                failures += 1
                print(f"  НЕТ {other!r} прошло проверку, хотя не должно")

        if sweep:
            language = "ru" if "ru" in by_language else next(iter(by_language))
            lib.ActivateKeyboardLayout(by_language[language], 0)
            probe.pump(0.2)
            layout = layout_for_window(int(probe.root.winfo_id()))
            word = PROBES[language][0]
            print(f"\nминимальная пауза down/up, слово {word!r}:")
            for press_ms in SWEEP_MS:
                got, elapsed = type_and_read(probe, sender, word, layout, press_ms)
                ok = got == word
                print(f"  {press_ms:5.1f} мс — {'целиком' if ok else 'ПОТЕРИ'}: "
                      f"{got!r} ({elapsed:.0f} мс на слово)")
    finally:
        probe.close()

    print("\nитог:", "все проверки прошли" if not failures else f"{failures} расхождений")
    return 1 if failures else 0


def run_window(process: str, text: str) -> int:
    """Печать в чужое окно: последний пункт T-23, сверяется глазами."""
    hwnd = find_window(WindowSpec(process=process))
    if not hwnd:
        print(f"окно процесса {process} не найдено")
        return 1
    print(f"окно {hwnd}, поставь курсор в поле ввода игры; печать через 5 с")
    for left in range(5, 0, -1):
        print(f"  {left}...", flush=True)
        time.sleep(1)

    layout = layout_for_window(hwnd)
    print(f"раскладка окна: {layout.hkl:#010x} ({language_of(layout.hkl)})")
    sender = InputSender(dry_run=False, press_ms=20.0)
    try:
        typed = sender.type_text(text, layout)
    except LayoutError as exc:
        print(f"отказ: {exc}")
        return 1
    print(f"отправлено знаков: {typed} из {len(text)} — сверь с тем, что в поле")
    return 0


def main() -> int:
    ensure_dpi_awareness()
    parser = argparse.ArgumentParser(description="Проверка печати (T-23)")
    parser.add_argument("--window", default="", help="печатать в окно процесса, например dota2.exe")
    parser.add_argument("--text", default="рошан", help="что печатать в режиме --window")
    parser.add_argument("--probe", action="store_true",
                        help="печать в своё окно на Tk (нужен фокус, кликнуть по окну)")
    parser.add_argument("--sweep", action="store_true",
                        help="искать минимальную паузу down/up (только с --probe)")
    args = parser.parse_args()

    if args.window:
        return run_window(args.window, args.text)
    if args.probe or args.sweep:
        return run_probe(args.sweep)
    return run_roundtrip()


if __name__ == "__main__":
    raise SystemExit(main())
