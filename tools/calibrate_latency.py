"""T-11 на живом стенде: сквозная задержка в реальной миниигре.

Действие — F9 (пауза). Каждое нажатие даёт видимое изменение, обратное
нажатие возвращает состояние между замерами.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Скрипт запускается и без выставленного PYTHONPATH: корень проекта — на
# каталог выше tools/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from solver.calibration.latency import calibrate_latency
from solver.capture.base import open_grabber
from solver.capture.window import (
    client_rect_on_screen,
    is_foreground,
    is_region_visible,
    require_window,
)
from solver.config import Profile
from solver.control.panic import PanicSwitch
from solver.control.sendinput import InputSender

SAMPLES = 20


def main() -> int:
    profile = Profile.load("lockpick")
    hwnd = require_window(profile.window)
    client = client_rect_on_screen(hwnd)
    roi = profile.resolve_roi(client)
    print(f"окно {client.width}x{client.height}, ROI {roi.region}")

    for left in range(8, 0, -1):
        print(f"  открой миниигру и вернись в Dota, старт через {left}...", flush=True)
        time.sleep(1)

    deadline = time.time() + 40
    while time.time() < deadline and not (is_foreground(hwnd) and is_region_visible(hwnd, roi)):
        time.sleep(0.25)
    if not is_foreground(hwnd):
        print("окно не вышло на передний план")
        return 1

    switch = PanicSwitch("f12")
    switch.arm()
    sender = InputSender(dry_run=False, press_ms=20.0, blocked_reason=switch.reason)
    switch.require_armed()
    print(f"аварийная клавиша: {switch.status()}", flush=True)

    # Измеряем СНЯТИЕ паузы, а не постановку: на паузе сцена статична, шум
    # падает до нуля, и порог ловит самое начало отклика. На движущейся
    # сцене стрелка сама меняет 1-3% пикселей за 60 мс, порог приходится
    # держать выше, и замер съезжает на середину анимации.
    print("ставлю игру на паузу...", flush=True)
    sender.key("f9")
    time.sleep(0.8)

    def unpause() -> float | None:
        return sender.key("f9")

    def restore(attempt: int, sample) -> None:
        delay = f"{sample.delay_ms:6.1f} мс" if sample else "  реакции нет"
        print(f"  замер {attempt + 1:2}/{SAMPLES}: {delay}", flush=True)
        time.sleep(0.35)
        sender.key("f9")  # вернуть паузу, этот вызов не измеряется

    try:
        with open_grabber("dxcam", roi) as grabber:
            model = calibrate_latency(
                grabber,
                unpause,
                samples=SAMPLES,
                settle=0.55,
                noise_seconds=1.2,
                timeout=1.0,
                on_sample=restore,
            )
    finally:
        switch.disarm()

    print()
    print(f"СКВОЗНАЯ ЗАДЕРЖКА D = {model.median_ms:.1f} мс, MAD = {model.mad_ms:.1f} мс "
          f"({model.samples} замеров)")
    print(f"надёжность: {'да' if model.is_reliable else 'НЕТ, разброс велик'}")

    profile.latency = model
    profile.save(overwrite=True)
    print("записано в profiles/lockpick.json")

    # Сопоставление с окном попадания из разбора миниигры
    for width, label in ((28.0, "свежий сектор"), (14.0, "половина жизни"), (7.0, "доживающий")):
        window_ms = 1000 * width / 128.5
        print(f"  окно {label:16} {window_ms:5.0f} мс -> запас {window_ms / model.median_ms:.1f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
