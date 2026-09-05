"""Прогон «Сапожного сноса» на живой игре.

Запуск:
    play_boot.py                 — вхолостую, только печатает решения
    play_boot.py --live          — с настоящим управлением
    play_boot.py --live --record — и с записью для разбора

Тележка ходит клавишами A и D; первый выстрел мышью игрок делает сам.

F12 останавливает всё и отпускает зажатую клавишу.
F8 — тумблер: скрипт отпускает управление, играет человек; повторное нажатие
возвращает управление скрипту. Нужен там, где на поле остались одни
неуязвимые кирпичи: уровень не пройти, разгон сапога не сбросить, и выбраться
из этого можно только прицельной игрой, на которую слежение не способно.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from solver.capture.base import Frame, open_grabber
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
from solver.control.panic import PanicSwitch
from solver.control.sendinput import InputSender
from solver.recording.recorder import Recorder, estimate_disk, make_directory
from solver.solvers.boot_breaker import BootBreakerSolver
from solver.vision.boot_breaker import BootBreakerDetector
from solver.vision.debug import DebugView

KEYS = {-1: "a", 1: "d"}


class Wheel:
    """Руль: держит нажатой ту клавишу, которая соответствует курсу.

    Отдельный класс, потому что тут легко насорить: если менять курс, не
    отпустив прежнюю клавишу, игра получит зажатыми обе сразу, и тележка
    встанет. Отпускание идёт первым всегда.
    """

    def __init__(self, sender: InputSender) -> None:
        self.sender = sender
        self.held: str | None = None

    def steer(self, direction: int) -> None:
        want = KEYS.get(direction)
        if want == self.held:
            return
        if self.held is not None:
            self.sender.key_up(self.held)
            self.held = None
        if want is not None and self.sender.key_down(want):
            self.held = want

    def release(self) -> None:
        if self.held is not None:
            self.sender.key_up(self.held)
            self.held = None


def wait_ready(hwnd: int, roi, seconds: int) -> bool:
    """Дать человеку вернуться в игру и дождаться, пока область видна."""
    for left in range(seconds, 0, -1):
        print(f"  вернись в Dota, старт через {left}...", flush=True)
        time.sleep(1)
    deadline = time.time() + 40
    while time.time() < deadline:
        if is_foreground(hwnd) and is_region_visible(hwnd, roi):
            return True
        time.sleep(0.25)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Прогон «Сапожного сноса»")
    parser.add_argument("--live", action="store_true", help="слать настоящие нажатия")
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--profile", default="boot-breaker")
    parser.add_argument("--debug-view", action="store_true")
    parser.add_argument("--record", action="store_true", help="писать кадры и события")
    parser.add_argument("--deadband", type=float, default=None,
                        help="мёртвая зона в пикселях; меньше 30 тележка начнёт "
                             "колебаться, она проходит 32 px за кадр")
    parser.add_argument("--countdown", type=int, default=5)
    parser.add_argument("--toggle-key", default="f8",
                        help="тумблер ручного управления; пусто — выключить")
    args = parser.parse_args()

    dpi_mode = ensure_dpi_awareness()
    try:
        profile = Profile.load(args.profile)
    except (ProfileError, FileNotFoundError) as exc:
        print(f"профиль не открылся: {exc}")
        print("Если профиля ещё нет, сперва выдели область мышью:\n"
              "  .\\.dotavenv\\Scripts\\python.exe -c \"from solver.calibration.roi "
              f"import calibrate_roi; calibrate_roi('{args.profile}')\"")
        return 1

    hwnd = require_window(profile.window)
    client = client_rect_on_screen(hwnd)
    roi = profile.resolve_roi(client)
    print(f"ROI {roi.region} ({roi.width}x{roi.height}), DPI {dpi_mode}")
    print("РЕЖИМ:", "БОЕВОЙ, тележка пойдёт сама" if args.live else "вхолостую")
    print("первый выстрел мышью делаешь сам")

    if not wait_ready(hwnd, roi, args.countdown):
        print("окно не вышло на передний план")
        return 1

    switch = PanicSwitch("f12")
    switch.arm()
    if args.live:
        switch.require_armed()

    toggle: HotkeyLatch | None = None
    if args.toggle_key:
        toggle = HotkeyLatch(args.toggle_key)
        try:
            toggle.start()
            print(f"тумблер ручного управления: {args.toggle_key.upper()}")
        except HotkeyError as exc:
            print(f"тумблер недоступен: {exc}")
            toggle = None

    recorder: Recorder | None = None
    if args.record:
        shape = (roi.height, roi.width, 3)
        directory = make_directory("boot-run")
        recorder = Recorder(directory, roi, monitor=primary_monitor_rect(),
                            grabber="dxcam", frame_shape=shape, client=client,
                            profile=profile, dpi_mode=dpi_mode)
        print(f"запись: {directory.name} ({estimate_disk(shape, 45.0, args.seconds)})")

    sender = InputSender(dry_run=not args.live, press_ms=20.0,
                         blocked_reason=switch.reason,
                         on_event=(lambda kind, **detail: recorder.event(kind, **detail))
                         if recorder is not None else None)
    detector = BootBreakerDetector()
    solver = BootBreakerSolver(**({"deadband": args.deadband}
                                  if args.deadband is not None else {}))
    wheel = Wheel(sender)
    view = DebugView("boot-breaker", max_fps=20, enabled=args.debug_view)
    # Зажатая клавиша, оставленная после аварийной остановки, продолжит
    # уводить тележку в стену.
    switch.on_trip(wheel.release)

    previous: Frame | None = None
    manual = False
    covered = False
    checked_at = 0.0
    frames = 0
    covered_frames = 0
    said_stuck = False
    said_waiting = False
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

                # Захватывается область экрана, а не окно: стоит игре уйти на
                # задний план, и в кадр пойдёт чужое окно, а нажатия — в него
                # же (FR-WIN-6). Один такой прогон уже дал десять минут мусора,
                # где бот жал A и D в браузер.
                now = time.perf_counter()
                if now - checked_at > 0.25:
                    checked_at = now
                    visible = is_foreground(hwnd) and is_region_visible(hwnd, roi)
                    if visible == covered:
                        covered = not visible
                        wheel.release()
                        print("ИГРА НЕ НА ПЕРЕДНЕМ ПЛАНЕ: руки убрал, жду" if covered
                              else "игра снова видна, продолжаю", flush=True)
                        if recorder is not None:
                            recorder.event("occluded" if covered else "visible")
                if covered:
                    covered_frames += 1
                    previous = frame
                    continue

                if toggle is not None and toggle.triggered:
                    toggle.reset()
                    manual = not manual
                    wheel.release()
                    print("УПРАВЛЕНИЕ: " + ("у тебя, скрипт молчит"
                                            if manual else "снова у скрипта"), flush=True)
                    if recorder is not None:
                        recorder.event("manual", on=manual)

                observation = detector.detect(frame, previous)
                previous = frame
                if view.enabled:
                    view.show(detector.annotate(frame, observation))

                if solver.stuck and not said_stuck:
                    said_stuck = True
                    print("  ТУПИК: кирпичей не убавляется — сапогу до них не "
                          "достать. F8 — взять управление", flush=True)
                elif not solver.stuck:
                    said_stuck = False

                if solver.waiting and not said_waiting:
                    said_waiting = True
                    print("  ЖДУ ВЫСТРЕЛА: сапога на поле нет. Игра просит "
                          "выбрать позицию — выстрели мышью", flush=True)
                elif not solver.waiting:
                    said_waiting = False

                action = solver.on_observation(observation)
                if manual or action is None:
                    continue
                print(f"  {action.reason}", flush=True)
                if recorder is not None:
                    recorder.event("steer", t=action.at, **action.detail)
                wheel.steer(action.detail["direction"])
    finally:
        wheel.release()
        switch.disarm()
        if toggle is not None:
            toggle.stop()
        view.stop()
        if recorder is not None:
            recorder.close()

    elapsed = time.perf_counter() - started
    print(f"\nкадров {frames} за {elapsed:.1f} с ({frames / max(elapsed, 1e-9):.1f} к/с)")
    print(detector.stats())
    print(f"смен курса: {solver.changes}")
    if covered_frames:
        print(f"кадров с перекрытой игрой: {covered_frames} "
              f"({covered_frames / max(frames, 1):.0%}) — в это время бот молчал")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
