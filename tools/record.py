"""Запись ROI миниигры на диск — без солвера и без ввода.

Нужна первым шагом для каждой новой миниигры: механика описывается по
записи, а не по гайдам ([PRD Р1](../docs/PRD.md)). До сих пор запись умел
только `play_lockpick.py --record`, то есть в нагрузку к боевому прогону.

Запуск:
    record.py automaton-attack --seconds 60
    record.py automaton-attack --seconds 60 --label first-try

F12 останавливает запись досрочно; meta.json дописывается в любом случае.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
from solver.control.panic import PanicSwitch
from solver.recording.recorder import (
    Recorder,
    estimate_disk,
    make_directory,
    run_recording,
)


def wait_ready(hwnd: int, roi, seconds: int) -> bool:
    """Дать человеку вернуться в игру и дождаться, пока область видна.

    Захватывается область экрана, а не окно: если поверх лежит терминал, в
    кадры пойдёт он — молча и без единой ошибки (FR-WIN-6).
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Запись ROI миниигры")
    parser.add_argument("profile", help="имя профиля, например automaton-attack")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--label", default="", help="суффикс имени каталога записи")
    parser.add_argument("--countdown", type=int, default=7,
                        help="сколько секунд дать на возврат в игру")
    args = parser.parse_args()

    dpi_mode = ensure_dpi_awareness()

    try:
        profile = Profile.load(args.profile)
    except (ProfileError, FileNotFoundError) as exc:
        print(f"профиль не открылся: {exc}")
        print(
            "Если профиля ещё нет, сперва выдели область мышью:\n"
            "  .\\.dotavenv\\Scripts\\python.exe -c \"from solver.calibration.roi "
            f"import calibrate_roi; calibrate_roi('{args.profile}')\""
        )
        return 1

    hwnd = require_window(profile.window)
    client = client_rect_on_screen(hwnd)
    roi = profile.resolve_roi(client)
    shape = (roi.height, roi.width, 3)

    label = args.label or profile.name
    print(f"профиль {profile.name}: ROI {roi.region} ({roi.width}x{roi.height}), DPI {dpi_mode}")
    print(estimate_disk(shape, 95.0, args.seconds))

    if not wait_ready(hwnd, roi, args.countdown):
        print("окно не вышло на передний план — запись отменена")
        return 1

    switch = PanicSwitch("f12")
    switch.arm()

    directory = make_directory(label)
    print(f"пишу в {directory.name}, {args.seconds:.0f} с, F12 — стоп", flush=True)

    recorder = Recorder(
        directory,
        roi,
        monitor=primary_monitor_rect(),
        grabber="dxcam",
        frame_shape=shape,
        client=client,
        profile=profile,
        dpi_mode=dpi_mode,
    )
    started = time.perf_counter()
    try:
        with open_grabber("dxcam", roi) as grabber:
            frames = run_recording(
                grabber,
                recorder,
                seconds=args.seconds,
                should_stop=lambda: switch.tripped,
                region_visible=lambda: is_region_visible(hwnd, roi),
            )
    finally:
        meta = recorder.close()
        switch.disarm()

    elapsed = time.perf_counter() - started
    print(f"готово: {frames} кадров за {elapsed:.1f} с "
          f"({frames / elapsed:.1f} к/с), каталог {directory}")
    if meta is not None:
        print("meta.json записан")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
