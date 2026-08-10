"""Реактивный решатель «Взлома замка» на живой игре.

Запуск:
    play_lockpick.py            — вхолостую, только печатает решения
    play_lockpick.py --live     — с настоящими кликами

F12 останавливает в любой момент.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

from solver.capture.base import open_grabber
from solver.capture.window import (
    client_rect_on_screen,
    is_foreground,
    is_region_visible,
    require_window,
)
from solver.config import Profile
from solver.control.panic import PanicSwitch
from solver.control.scheduler import ActionScheduler
from solver.control.sendinput import InputSender
from solver.solvers.lockpick_predictive import LockpickPredictiveSolver
from solver.solvers.lockpick_reactive import LockpickReactiveSolver
from solver.vision.debug import DebugView
from solver.vision.lockpick import DialGeometry, LockpickDetector, estimate_geometry


def wait_ready(hwnd, roi, seconds: int) -> bool:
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="слать настоящие клики")
    parser.add_argument("--seconds", type=float, default=25.0)
    parser.add_argument("--debug-view", action="store_true")
    parser.add_argument("--boost", action="store_true", help="держать ПКМ (ускорение)")
    parser.add_argument("--restart", action="store_true", help="перезапускать партию кликом")
    parser.add_argument("--idle-restart", type=float, default=2.0,
                        help="через сколько секунд без стрелки считать партию оконченной")
    parser.add_argument("--min-sector", type=float, default=3.0,
                        help="минимальная ширина сектора в градусах")
    parser.add_argument("--solver", choices=("predictive", "reactive"), default="predictive")
    parser.add_argument("--min-width", type=float, default=6.0,
                        help="минимальная ширина цели на момент прилёта клика")
    args = parser.parse_args()

    profile = Profile.load("lockpick")
    latency = profile.require_latency()
    hwnd = require_window(profile.window)
    client = client_rect_on_screen(hwnd)
    roi = profile.resolve_roi(client)
    print(f"ROI {roi.region}, задержка D={latency.median_ms:.1f} мс (MAD {latency.mad_ms:.1f})")
    print("РЕЖИМ:", "БОЕВОЙ, клики уйдут в игру" if args.live else "вхолостую, кликов не будет")

    if not wait_ready(hwnd, roi, 7):
        print("окно не готово")
        return 1

    switch = PanicSwitch("f12")
    switch.arm()
    sender = InputSender(dry_run=not args.live, press_ms=20.0, blocked_reason=switch.reason)
    if args.live:
        switch.require_armed()

    view = DebugView("lockpick", max_fps=25, enabled=args.debug_view)
    scheduler = ActionScheduler(blocked_reason=switch.reason)
    switch.on_trip(scheduler.cancel_all)

    laps: list[float] = []
    fired = 0
    occluded_frames = 0
    pending = None
    try:
        with open_grabber("dxcam", roi) as grabber:
            if profile.dial is not None:
                # Геометрия посчитана один раз по записи и лежит в профиле.
                # Живая калибровка зависит от того, что успело произойти за
                # секунды наблюдения: из трёх прогонов верной вышла одна.
                geometry = DialGeometry.from_spec(profile.dial, (roi.width, roi.height))
                print(f"геометрия из профиля: центр {geometry.center[0]:.0f},"
                      f"{geometry.center[1]:.0f}, кольцо {geometry.inner}..{geometry.outer}")
            else:
                print("геометрии в профиле нет, калибрую вживую (~6 с движения)...", flush=True)
                frames = []
                deadline = time.perf_counter() + 6.0
                last_kept = 0.0
                while time.perf_counter() < deadline and len(frames) < 60:
                    frame = grabber.grab()
                    if frame is None:
                        continue
                    if frame.t - last_kept >= 0.08:
                        frames.append(frame.image.copy())
                        last_kept = frame.t
                geometry = estimate_geometry(frames)

            detector = LockpickDetector(geometry, min_sector_deg=args.min_sector,
                                        min_needle_weight=4.0)
            if args.solver == "predictive":
                solver = LockpickPredictiveSolver(
                    latency_s=latency.seconds, min_width_deg=args.min_width
                )
            else:
                solver = LockpickReactiveSolver(latency_s=latency.seconds)
            print(f"солвер: {args.solver}")
            view.start()
            scheduler.start()

            if args.boost:
                # Отпускание вешаем на аварийную клавишу: зажатая кнопка,
                # оставленная после остановки, продолжит действовать в игре.
                switch.on_trip(lambda: sender.release_button("right"))

            def start_round() -> None:
                """Начать партию и зажать ускорение заново.

                Удержание ПКМ не переживает смену партии: в первом прогоне
                оно работало, во втором и третьем — уже нет. Игра, судя по
                всему, сбрасывает состояние кнопки на переходе, поэтому
                зажимаем после каждого старта, а не однажды.
                """
                if args.boost:
                    sender.release_button("right")
                sender.click("left")          # курсор лежит на кнопке старта
                time.sleep(1.0)
                if args.boost:
                    sender.press_button("right")
                solver.reset()

            # Стартуем сами: первые секунды важны, стрелка может появиться
            # прямо у сектора, и особенно обидно упустить синий.
            print(f"работаю {args.seconds:.0f} с, F12 — стоп", flush=True)
            if args.restart:
                start_round()
            elif args.boost:
                sender.press_button("right")
            started = time.perf_counter()
            last_seen = time.perf_counter()
            restarts = 0
            occluded_frames = 0
            checked_at = 0.0
            visible = True
            while time.perf_counter() - started < args.seconds and not switch.tripped:
                loop_started = time.perf_counter()

                # Проверяем видимость по ходу, а не только на старте: стоит
                # переключиться на терминал — и в кадр пойдёт он, молча и
                # без единой ошибки (FR-WIN-6a).
                if loop_started - checked_at > 0.25:
                    checked_at = loop_started
                    now_visible = is_region_visible(hwnd, roi)
                    if now_visible != visible:
                        visible = now_visible
                        print("  область " + ("снова видна" if visible else "ПЕРЕКРЫТА"), flush=True)
                if not visible:
                    occluded_frames += 1

                frame = grabber.grab()
                if frame is None:
                    continue
                observation = detector.detect(frame)

                # Партия кончилась, если стрелки давно нет. Курсор лежит на
                # кнопке продолжения, поэтому одного клика хватает, чтобы
                # начать заново. Серия попыток нужна не только для отладки:
                # раскладка синих секторов случайна, и по одной партии судить
                # о качестве нельзя.
                if observation is None:
                    if args.restart and time.perf_counter() - last_seen > args.idle_restart:
                        restarts += 1
                        print(f"  партия не идёт — старт #{restarts}", flush=True)
                        start_round()
                        last_seen = time.perf_counter()
                    continue
                last_seen = time.perf_counter()

                action = solver.on_observation(observation)
                if action is not None:
                    # Снимаем предыдущий план ПЕРЕД постановкой нового.
                    # Без этого каждый пересчёт добавлял ещё один клик: за
                    # партию накопилось 192 отправленных нажатия вместо
                    # полутора десятков (FR-SLV-5, FR-SCH-5).
                    if pending is not None:
                        scheduler.cancel(pending)
                        pending = None
                    if action.kind == "cancel":
                        print(f"  план снят: {action.reason}", flush=True)
                    else:
                        fired += 1
                        print(f"  {action.reason}", flush=True)
                        pending = scheduler.fire_at(
                            max(action.at, time.perf_counter()),
                            lambda: sender.click("left"),
                            tag="hack",
                        )
                if args.debug_view:
                    view.show(detector.annotate(frame, observation))
                laps.append((time.perf_counter() - loop_started) * 1000)
    finally:
        if args.boost:
            sender.release_button("right")
        scheduler.stop()
        view.stop()
        switch.disarm()

    print()
    print(f"остановлено: {switch.status()}")
    print(f"цикл: {len(laps)} итераций, медиана {statistics.median(laps):.2f} мс, "
          f"p99 {sorted(laps)[int(len(laps) * 0.99) - 1]:.2f} мс" if laps else "итераций нет")
    if occluded_frames:
        print(f"ВНИМАНИЕ: {occluded_frames} итераций область была перекрыта — "
              f"в кадр шло чужое окно, эти данные ничего не значат")
    print(f"детектор: {detector.stats.summary()}")
    print(f"солвер: {solver.summary()}")
    print(f"планировщик: {scheduler.stats.summary()}")
    print(f"ввод: отправлено {sender.sent}, заблокировано {sender.blocked}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
