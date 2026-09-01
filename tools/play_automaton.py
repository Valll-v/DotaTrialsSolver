"""Прогон «Атаки автоматонов» на живой игре.

Запуск:
    play_automaton.py                 — вхолостую, только печатает решения
    play_automaton.py --live          — с настоящим набором
    play_automaton.py --live --record — и с записью для разбора

F12 останавливает в любой момент, в том числе посреди слова.

F8 — ручная подстраховка: игра ставится на паузу (F9), поверх открывается
окошко, куда можно впечатать слово, которое бот не осилил. По Enter пауза
снимается и слово уходит в игру; введённое запоминается в словаре навсегда.
Проверено вживую: пауза замораживает всё, лимита на неё нет, а ввод во время
паузы игра игнорирует — поэтому порядок строго «снять паузу, затем печатать».

Мышь не нужна нигде: миниигра целиком клавиатурная.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from solver.capture.base import open_grabber
from solver.capture.window import (
    client_rect_on_screen,
    ensure_dpi_awareness,
    is_foreground,
    is_region_visible,
    primary_monitor_rect,
    require_window,
)
from solver.config import Profile, ProfileError
from solver.control.hotkey import HotkeyError, HotkeyLatch
from solver.control.layout import LayoutError, layout_for_window
from solver.control.panic import PanicSwitch
from solver.control.scheduler import TimerResolution
from solver.control.sendinput import InputSender
from solver.recording.recorder import Recorder, estimate_disk, make_directory
from solver.solvers.automaton_attack import AutomatonAttackSolver
from solver.vision.automaton_attack import AutomatonAttackDetector
from solver.vision.debug import DebugView
from solver.vision.text import dictionary, remember_word


def wait_ready(hwnd: int, roi, seconds: int) -> bool:
    """Дать человеку вернуться в игру и дождаться, пока область видна.

    Чтобы разрешить запуск, из Dota приходится уйти в терминал, и к моменту
    старта фокус на игре потерян. Ждём его обратно, иначе в кадр пойдёт
    терминал (FR-WIN-6) — это уже портило замеры.
    """
    for left in range(seconds, 0, -1):
        print(f"  вернись в Dota, старт через {left}...", flush=True)
        time.sleep(1)
    deadline = time.time() + 40
    while time.time() < deadline:
        if is_foreground(hwnd) and is_region_visible(hwnd, roi):
            return True
        time.sleep(0.25)
    return False


def prompt_word() -> str:
    """Окошко для слова. Enter — отправить, Esc — отмена.

    Окно поверх всех, но фокус Windows фоновому процессу не отдаёт — по полю,
    возможно, придётся один раз кликнуть. Игра в этот момент на паузе, так
    что спешить некуда.
    """
    import tkinter as tk

    root = tk.Tk()
    root.title("Слово для игры — Enter отправить, Esc отмена")
    root.attributes("-topmost", True)
    root.geometry("+560+330")
    var = tk.StringVar()
    entry = tk.Entry(root, textvariable=var, font=("Consolas", 22), width=32)
    entry.pack(padx=16, pady=14)
    result: dict[str, str] = {}

    def submit(_event: object = None) -> None:
        result["text"] = var.get()
        root.destroy()

    def cancel(_event: object = None) -> None:
        result["text"] = ""
        root.destroy()

    entry.bind("<Return>", submit)
    root.bind("<Escape>", cancel)
    root.protocol("WM_DELETE_WINDOW", cancel)
    entry.focus_force()
    root.mainloop()
    return " ".join(result.get("text", "").upper().split())


def focus_game(hwnd: int, seconds: float = 3.0) -> bool:
    """Вернуть фокус игре. Сейчас фокус у нашего окошка, а переднему окну
    Windows разрешает отдавать фокус кому угодно."""
    import ctypes

    user32 = ctypes.windll.user32
    deadline = time.time() + seconds
    while time.time() < deadline:
        user32.SetForegroundWindow(hwnd)
        time.sleep(0.15)
        if is_foreground(hwnd):
            return True
    return False


def manual_assist(hwnd: int, sender: InputSender, solver: AutomatonAttackSolver,
                  recorder: Recorder | None) -> None:
    """Пауза -> окошко -> снятие паузы -> набор. Слово уходит в словарь."""
    print("ПОДСТРАХОВКА: ставлю паузу, жду слово в окошке...", flush=True)
    sender.key("f9")
    if recorder is not None:
        recorder.event("assist-open")
    word = prompt_word()

    if not focus_game(hwnd):
        # Печатать без фокуса на игре нельзя: знаки уйдут в чужое окно.
        # Пауза остаётся стоять — её видно, и её легко снять руками.
        print("  фокус не вернулся в игру: пауза НЕ снята, сними её сам (F9)",
              flush=True)
        if recorder is not None:
            recorder.event("assist-lost-focus", text=word)
        return

    sender.key("f9")
    if not word:
        print("  отменено, пауза снята", flush=True)
        return
    try:
        sent = sender.type_text(word.replace(" ", "").lower(), layout_for_window(hwnd))
    except LayoutError as exc:
        print(f"  отказ раскладки: {exc}", flush=True)
        return
    solver.note_typed(word, time.perf_counter())
    learned = remember_word(word)
    print(f"  отправлено {sent} знаков: {word!r}"
          + (" — записал в словарь" if learned else ""), flush=True)
    if recorder is not None:
        recorder.event("assist-typed", text=word, sent=sent, learned=learned)



def run_sweep(hwnd: int, sender: InputSender, switch: PanicSwitch,
              recorder: Recorder | None, grabber, seconds: float,
              gap_ms: float) -> None:
    """Перебор алфавита без всякого чтения.

    Держится на том, что игра **игнорирует неверную букву**: раз так, полный
    проход A-Z гарантированно продвигает слово ровно на один знак, каким бы
    оно ни было. Читать при этом нечего — отсюда и смысл опыта: сравнить
    счёт с обычным режимом и узнать, чего стоит распознавание.

    Гипотеза, ради которой это и затевалось: у каждого слова на экране свой
    указатель (на скриншоте у двух слов разом подсвечена первая буква), и
    тогда один проход двигает **все** слова, а не одно.
    """
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    layout = layout_for_window(hwnd)
    started = time.perf_counter()
    sweeps = 0
    frames = 0
    print(f"ПЕРЕБОР: гоню A-Z по кругу {seconds:.0f} с, F12 — стоп", flush=True)

    # Пауза между проходами — это обычный сон, а Windows без timeBeginPeriod
    # спит квантами 15.6 мс: просьба поспать 4 мс превратилась бы в 16, и темп
    # упёрся бы не в игру, а в разрешение таймера (FR-SCH-2).
    timer = TimerResolution(1)
    timer.begin()
    try:
        sweeps, frames = _sweep_loop(sender, switch, recorder, grabber, layout,
                                     alphabet, started, seconds, gap_ms)
    finally:
        timer.end()

    elapsed = time.perf_counter() - started
    print(f"\nпроходов {sweeps} за {elapsed:.1f} с "
          f"({sweeps / max(elapsed, 1e-9):.1f} в секунду, "
          f"{elapsed / max(sweeps, 1) * 1000:.1f} мс на проход)")
    print(f"знаков отправлено: {sweeps * len(alphabet)}, "
          f"это {sweeps * len(alphabet) / max(elapsed, 1e-9):.0f} в секунду")
    if recorder is not None:
        print(f"кадров записано: {frames}")


def _sweep_loop(sender: InputSender, switch: PanicSwitch,
                recorder: Recorder | None, grabber, layout, alphabet: str,
                started: float, seconds: float, gap_ms: float) -> tuple[int, int]:
    """Собственно цикл перебора. Возвращает (проходов, кадров)."""
    sweeps = 0
    frames = 0
    while time.perf_counter() - started < seconds and not switch.tripped:
        if recorder is not None:
            frame = grabber.grab()
            if frame is not None:
                recorder.write(frame)
                frames += 1
        # Весь алфавит уходит одним вызовом SendInput. По знакам проход стоил
        # бы 52 мс, из которых почти всё — сон между нажатием и отпусканием;
        # залпом он уходит за 0.11 мс, и темп задаёт уже только пауза ниже.
        sent = sender.type_burst(alphabet, layout)
        if sent < len(alphabet):
            break                      # аварийная остановка перед залпом
        sweeps += 1
        if recorder is not None and sweeps % 20 == 0:
            recorder.event("sweep", count=sweeps)
        if gap_ms > 0:
            time.sleep(gap_ms / 1000.0)
    return sweeps, frames



def main() -> int:
    parser = argparse.ArgumentParser(description="Прогон «Атаки автоматонов»")
    parser.add_argument("--live", action="store_true", help="слать настоящие нажатия")
    parser.add_argument("--seconds", type=float, default=70.0)
    parser.add_argument("--profile", default="automaton-attack")
    parser.add_argument("--debug-view", action="store_true")
    parser.add_argument("--record", action="store_true", help="писать кадры и события")
    parser.add_argument("--press-ms", type=float, default=1.0,
                        help="пауза между нажатием и отпусканием знака. "
                             "Единица проверена на стенде: игра знаков не теряет, "
                             "рекорд 31 000 получен именно так. Общее правило "
                             "проекта (15-25 мс) писалось про клики мышью в другой "
                             "миниигре и сюда не переносится")
    parser.add_argument("--gap-ms", type=float, default=None,
                        help="пауза между знаками; по умолчанию равна --press-ms. "
                             "Вместе они дают цену знака: 20+20 это 40 мс, то есть "
                             "0.8 с на фразу из двадцати букв")
    parser.add_argument("--min-gap-ms", type=float, default=None,
                        help="нижняя пауза между любыми наборами; потолок темпа")
    parser.add_argument("--retry-ms", type=float, default=None,
                        help="через сколько дожимать то же слово")
    parser.add_argument("--sweep", action="store_true",
                        help="перебор: гнать A-Z по кругу, ничего не читая. "
                             "Опыт для сравнения с обычным режимом по счёту")
    parser.add_argument("--sweep-gap-ms", type=float, default=16.0,
                        help="пауза между проходами перебора. Сам проход уходит "
                             "залпом за 0.11 мс, так что темп задаёт только она: "
                             "16 мс это примерно кадр игры и 62 прохода в секунду, "
                             "8 мс — вдвое больше. Если ввод начнёт отставать от "
                             "происходящего, очередь забивается и паузу надо поднять")
    parser.add_argument("--cautious", action="store_true",
                        help="не набирать слова, которых нет в словаре")
    parser.add_argument("--countdown", type=int, default=5)
    parser.add_argument("--assist-key", default="f8",
                        help="клавиша ручной подстраховки; пусто — выключить")
    args = parser.parse_args()

    dpi_mode = ensure_dpi_awareness()
    try:
        profile = Profile.load(args.profile)
    except (ProfileError, FileNotFoundError) as exc:
        print(f"профиль не открылся: {exc}")
        return 1

    hwnd = require_window(profile.window)
    client = client_rect_on_screen(hwnd)
    roi = profile.resolve_roi(client)
    print(f"ROI {roi.region} ({roi.width}x{roi.height}), DPI {dpi_mode}")
    print("РЕЖИМ:", "БОЕВОЙ, нажатия уйдут в игру" if args.live else "вхолостую")
    print(f"словарь: {len(dictionary())} слов")

    if not wait_ready(hwnd, roi, args.countdown):
        print("окно не вышло на передний план")
        return 1

    switch = PanicSwitch("f12")
    switch.arm()
    if args.live:
        switch.require_armed()

    assist: HotkeyLatch | None = None
    if args.assist_key:
        assist = HotkeyLatch(args.assist_key)
        try:
            assist.start()
            print(f"подстраховка: {args.assist_key.upper()} — пауза и ручной ввод")
        except HotkeyError as exc:
            print(f"подстраховка недоступна: {exc}")
            assist = None

    recorder: Recorder | None = None
    if args.record:
        shape = (roi.height, roi.width, 3)
        directory = make_directory("automaton-run")
        recorder = Recorder(directory, roi, monitor=primary_monitor_rect(),
                            grabber="dxcam", frame_shape=shape, client=client,
                            profile=profile, dpi_mode=dpi_mode)
        print(f"запись: {directory.name} ({estimate_disk(shape, 60.0, args.seconds)})")

    sender = InputSender(dry_run=not args.live, press_ms=args.press_ms,
                         blocked_reason=switch.reason,
                         on_event=(lambda kind, **detail: recorder.event(kind, **detail))
                         if recorder is not None else None)
    if args.sweep:
        try:
            with open_grabber("dxcam", roi) as grabber:
                run_sweep(hwnd, sender, switch, recorder, grabber,
                          args.seconds, args.sweep_gap_ms)
        finally:
            switch.disarm()
            if assist is not None:
                assist.stop()
            if recorder is not None:
                recorder.close()
        return 0

    detector = AutomatonAttackDetector()
    solver = AutomatonAttackSolver(
        type_unknown=not args.cautious,
        **({"min_gap_s": args.min_gap_ms / 1000.0} if args.min_gap_ms is not None else {}),
        **({"retry_s": args.retry_ms / 1000.0} if args.retry_ms is not None else {}),
    )
    view = DebugView("automaton-attack", max_fps=20, enabled=args.debug_view)

    seen: Counter[str] = Counter()
    unknown: Counter[str] = Counter()
    typed = 0
    slowest = 0.0
    frames = 0
    started = time.perf_counter()
    print(f"работаю {args.seconds:.0f} с, F12 — стоп", flush=True)

    try:
        view.start()
        with open_grabber("dxcam", roi) as grabber:
            while time.perf_counter() - started < args.seconds and not switch.tripped:
                frame = grabber.grab()
                if frame is None:
                    time.sleep(0.0005)
                    continue
                frames += 1
                if recorder is not None:
                    recorder.write(frame)

                if assist is not None and assist.triggered:
                    assist.reset()
                    manual_assist(hwnd, sender, solver, recorder)
                    continue

                observation = detector.detect(frame)
                for word in observation.words:
                    seen[word.text] += 1
                    if word.text not in dictionary():
                        unknown[word.text] += 1
                # annotate стоит времени, поэтому только когда окно включено.
                if view.enabled:
                    view.show(detector.annotate(frame, observation))

                action = solver.on_observation(observation)
                if action is None:
                    continue

                text = action.detail["text"]
                print(f"  {action.reason}", flush=True)
                if recorder is not None:
                    recorder.event("plan", t=action.at, **action.detail)
                try:
                    # Раскладку спрашиваем перед каждым словом: человек может
                    # переключить её на ходу, и закешированная молча даст не
                    # те клавиши.
                    layout = layout_for_window(hwnd)
                    started_typing = time.perf_counter()
                    sent = sender.type_text(text, layout, gap_ms=args.gap_ms)
                    spent = (time.perf_counter() - started_typing) * 1000
                except LayoutError as exc:
                    print(f"  отказ: {exc}", flush=True)
                    if recorder is not None:
                        recorder.event("layout-refused", text=text, reason=str(exc))
                    continue
                if sent:
                    typed += 1
                    slowest = max(slowest, spent)
                    if spent > 500:
                        print(f"    набор занял {spent:.0f} мс на {sent} знаков — "
                              f"длинную фразу стоит печатать быстрее (--press-ms)",
                              flush=True)
    finally:
        switch.disarm()
        if assist is not None:
            assist.stop()
        view.stop()
        if recorder is not None:
            recorder.close()

    elapsed = time.perf_counter() - started
    print(f"\nкадров {frames} за {elapsed:.1f} с ({frames / max(elapsed, 1e-9):.1f} к/с)")
    print(detector.stats())
    print(f"слов набрано: {typed}, различных на экране: {len(seen)}")
    if slowest:
        print(f"самый долгий набор: {slowest:.0f} мс")
    if unknown:
        print("\nвстретились, но словаря в них нет — стоит дописать в "
              "solver/vision/templates/automaton_words.txt:")
        for text, count in unknown.most_common():
            print(f"  {text}  ({count} кадров)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
