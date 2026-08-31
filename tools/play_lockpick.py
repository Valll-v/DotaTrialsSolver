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
from pathlib import Path

# Скрипт запускается и без выставленного PYTHONPATH: корень проекта — на
# каталог выше tools/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from solver.capture.base import Frame, open_grabber
from solver.capture.window import (
    client_rect_on_screen,
    ensure_dpi_awareness,
    is_foreground,
    is_region_visible,
    primary_monitor_rect,
    require_window,
)
from solver.config import Profile
from solver.control.panic import PanicSwitch
from solver.control.scheduler import ActionScheduler
from solver.control.sendinput import InputSender
from solver.recording.recorder import Recorder, estimate_disk, make_directory
from solver.solvers.lockpick_predictive import LockpickPredictiveSolver
from solver.solvers.lockpick_reactive import LockpickReactiveSolver
from solver.vision.debug import DebugView
from solver.vision.lockpick import DialGeometry, LockpickDetector, estimate_geometry
from solver.vision.lockpick_score import read_score, read_time


class ScoreBoard:
    """Итог партии и сводка серии по счёту и таймеру с циферблата.

    Чтение бессостоятельное и может отдать None (стрелка по области, экран
    результата) — партию считаем по последнему прочитанному счёту. Смысл
    всей затеи в числе на партию: без него разброс между прогонами (59–95%
    распознавания при одном коде) хоронит любое сравнение вариантов.
    """

    def __init__(self, geometry: DialGeometry) -> None:
        self.geometry = geometry
        self.frames = 0
        self.score_hits = 0
        self.time_hits = 0
        self.score: int | None = None
        self.time: float | None = None
        self.rounds: list[int] = []

    def on_frame(self, frame: Frame) -> tuple[bool, bool]:
        """Прочитать кадр; вернуть (счёт изменился, время изменилось)."""
        self.frames += 1
        image = np.asarray(frame.image)
        score = read_score(image, self.geometry)
        seconds = read_time(image, self.geometry)
        score_changed = score is not None and score != self.score
        time_changed = seconds is not None and seconds != self.time
        if score is not None:
            self.score_hits += 1
            self.score = score
        if seconds is not None:
            self.time_hits += 1
            self.time = seconds
        return score_changed, time_changed

    def end_round(self) -> int | None:
        """Закрыть партию; вернуть её счёт, если он был прочитан."""
        final = self.score
        if final is not None:
            self.rounds.append(final)
        self.score = None
        self.time = None
        return final

    def summary(self) -> str:
        if not self.frames:
            return "кадров не было"
        text = (
            f"счёт читался на {self.score_hits / self.frames:.0%} кадров, "
            f"таймер на {self.time_hits / self.frames:.0%}"
        )
        if self.rounds:
            text += (
                f"; партий {len(self.rounds)}, счета {self.rounds}, "
                f"медиана {statistics.median(self.rounds):.0f}"
            )
        return text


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
    parser.add_argument("--record", action="store_true",
                        help="писать кадры и события прогона в recordings/ (T-20)")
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
    recorder: Recorder | None = None
    if args.record:
        shape = (roi.height, roi.width, 3)
        directory = make_directory("lockpick-run")
        recorder = Recorder(
            directory,
            roi,
            monitor=primary_monitor_rect(),
            grabber="dxcam",
            frame_shape=shape,
            client=client,
            profile=profile,
            dpi_mode=ensure_dpi_awareness(),
        )
        print(f"запись прогона: {directory.name} ({estimate_disk(shape, 95.0, args.seconds)})")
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
            board = ScoreBoard(geometry)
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
                final = board.end_round()
                if final is not None:
                    print(f"  итог партии: {final}", flush=True)
                if recorder is not None:
                    recorder.event("round-end", score=final)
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
                        if recorder is not None:
                            recorder.event("visible" if visible else "occluded")
                frame = grabber.grab()
                if frame is None:
                    continue
                # Считаем перекрытые КАДРЫ, а не обороты цикла: пустые
                # итерации крутятся тысячами в секунду, и счётчик по ним
                # изображал «8168 перекрытых» при восьми настоящих кадрах.
                if not visible:
                    occluded_frames += 1
                if recorder is not None:
                    recorder.write(frame, age_ms=(time.perf_counter() - frame.t) * 1000.0)

                score_changed, _ = board.on_frame(frame)
                if score_changed and recorder is not None:
                    recorder.event("score", t=frame.t, score=board.score, time=board.time)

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
                        if recorder is not None:
                            recorder.event("plan-cancel", t=frame.t, reason=action.reason)
                    else:
                        fired += 1
                        print(f"  {action.reason}", flush=True)
                        if recorder is not None:
                            recorder.event("plan", t=frame.t, at=action.at, reason=action.reason)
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
        if recorder is not None:
            meta = recorder.close()
            print(f"запись прогона: {recorder.directory.name}, {meta.frame_count} кадров")

    # Последняя партия ничем не завершилась — доложить и её.
    final = board.end_round()
    if final is not None:
        print(f"итог последней партии: {final}")

    print()
    print(f"остановлено: {switch.status()}")
    print(f"цикл: {len(laps)} итераций, медиана {statistics.median(laps):.2f} мс, "
          f"p99 {sorted(laps)[int(len(laps) * 0.99) - 1]:.2f} мс" if laps else "итераций нет")
    if occluded_frames:
        print(f"ВНИМАНИЕ: {occluded_frames} кадров область была перекрыта — "
              f"в них шло чужое окно, эти данные ничего не значат")
    print(f"детектор: {detector.stats.summary()}")
    print(f"счёт: {board.summary()}")
    print(f"солвер: {solver.summary()}")
    print(f"планировщик: {scheduler.stats.summary()}")
    print(f"ввод: отправлено {sender.sent}, заблокировано {sender.blocked}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
