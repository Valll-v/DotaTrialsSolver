"""Тесты интерфейса детектора и окна отладки (T-07).

GUI не открывается: DebugView проверяется с подменённым рендерером.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from solver.capture.base import Frame
from solver.vision.base import BaseDetector, Detector, Observation
from solver.vision.debug import DebugView
from solver.vision.stub import BrightnessDetector

SHAPE = (32, 32, 3)


def frame(fill: int = 128, t: float = 100.0, index: int = 0) -> Frame:
    return Frame(np.full(SHAPE, fill, np.uint8), t, index)


def noisy_frame(t: float = 100.0, index: int = 0, seed: int = 0) -> Frame:
    rng = np.random.default_rng(seed)
    return Frame(rng.integers(0, 255, SHAPE, dtype=np.uint8), t, index)


class SlowDetector(BaseDetector):
    name = "slow"

    def _detect(self, f: Frame) -> Observation | None:
        time.sleep(0.02)
        return Observation(t=f.t)


class TestObservation:
    def test_is_immutable(self):
        obs = Observation(t=1.0)
        with pytest.raises(Exception):
            obs.t = 2.0  # type: ignore[misc]

    def test_values_are_reachable_by_key(self):
        assert Observation(t=1.0, values={"angle": 42.0})["angle"] == 42.0

    def test_defaults_are_sane(self):
        obs = Observation(t=1.0)
        assert obs.confidence == 1.0 and dict(obs.values) == {}


class TestDetectorContract:
    def test_stub_satisfies_protocol(self):
        assert isinstance(BrightnessDetector(), Detector)

    def test_observation_time_is_the_frame_time(self):
        """FR-VIS-2: время съёмки, а не время распознавания.

        На этих временах солвер строит оценку скорости; подмена их
        временем обработки размыла бы её ровно на её нестабильность.
        """
        f = noisy_frame(t=12345.678)
        obs = BrightnessDetector().detect(f)
        assert obs is not None and obs.t == 12345.678

    def test_detector_is_stateless(self):
        """FR-VIS-6: тот же кадр — тот же ответ, в любом порядке.

        Состояние в детекторе сделало бы голден-тесты бессмысленными:
        результат зависел бы от того, что шло раньше.
        """
        detector = BrightnessDetector()
        frames = [noisy_frame(t=100.0 + i, index=i, seed=i) for i in range(5)]
        forward = [detector.detect(f) for f in frames]
        backward = [detector.detect(f) for f in reversed(frames)]
        assert forward == list(reversed(backward))

    def test_sanity_check_rejects_uniform_frame(self):
        """FR-VIS-4: однородный кадр — сломанный захват, а не содержимое.

        Отдать по нему число значило бы подсунуть солверу правдоподобный
        мусор, который потом объяснят чем угодно, кроме истинной причины.
        """
        assert BrightnessDetector().detect(frame(fill=0)) is None
        assert BrightnessDetector().detect(noisy_frame()) is not None


class TestStats:
    def test_counts_frames_and_detections(self):
        detector = BrightnessDetector()
        detector.detect(noisy_frame(seed=1))
        detector.detect(frame(fill=7))  # не пройдёт sanity-check
        assert detector.stats.frames == 2
        assert detector.stats.detected == 1
        assert detector.stats.miss_rate == pytest.approx(0.5)

    def test_measures_time(self):
        detector = SlowDetector()
        detector.detect(frame())
        assert detector.stats.max_ms >= 15.0

    def test_budget_overrun_warns_once(self, caplog):
        """В цикле на 95 к/с поток одинаковых предупреждений сам станет
        причиной опоздания.
        """
        detector = SlowDetector(budget_ms=1.0, window=4)
        with caplog.at_level("WARNING"):
            for _ in range(8):
                detector.detect(frame())
        assert sum("бюджете" in r.message for r in caplog.records) == 1

    def test_single_spike_does_not_warn(self, caplog):
        """Тревога по медиане окна, а не по кадру и не по средней.

        Единичные выбросы даёт то холодный старт, то сборщик мусора: на
        стенде замерено 25 мс при средней 0.28. Предупреждение, срабатывающее
        на них, приучает себя игнорировать — настоящую деградацию пропустят
        вместе с шумом. Средняя тоже не спасает: на малой выборке её
        определяет тот же единственный выброс, и первая версия этой проверки
        именно на этом и попалась.
        """

        class Spiky(BaseDetector):
            name = "spiky"

            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.calls = 0

            def _detect(self, f: Frame) -> Observation | None:
                self.calls += 1
                if self.calls == 1:
                    time.sleep(0.03)  # выброс на первом кадре
                return Observation(t=f.t)

        detector = Spiky(budget_ms=5.0, window=4)
        with caplog.at_level("WARNING"):
            for _ in range(60):
                detector.detect(frame())
        assert not any("бюджете" in r.message for r in caplog.records)
        # Но выброс обязан остаться видимым в сводке.
        assert detector.stats.max_ms >= 25.0

    def test_summary_is_readable(self):
        detector = BrightnessDetector()
        detector.detect(noisy_frame(seed=2))
        assert "кадров 1" in detector.stats.summary()


class TestAnnotate:
    def test_returns_a_copy(self):
        f = noisy_frame(seed=3)
        original = f.image.copy()
        canvas = BrightnessDetector().annotate(f, Observation(t=f.t))
        assert canvas is not f.image
        assert np.array_equal(f.image, original), "annotate испортил исходный кадр"

    def test_works_on_read_only_frames(self):
        """Кадры реплея приходят read-only из memmap (FR-RPL-1a)."""
        image = np.full(SHAPE, 128, np.uint8)
        image.flags.writeable = False
        f = Frame(image, 100.0, 0)
        canvas = BrightnessDetector().annotate(f, None)
        assert canvas.flags.writeable

    def test_annotates_missing_observation(self):
        canvas = BrightnessDetector().annotate(frame(), None)
        assert canvas.shape == SHAPE

    def test_annotation_changes_pixels(self):
        """Подписи должны быть видны, иначе окно отладки бесполезно."""
        f = frame(fill=0)
        canvas = BrightnessDetector().annotate(f, Observation(t=f.t, values={"mean": 1.0}))
        assert not np.array_equal(canvas, f.image)


class Recorder:
    """Подставной рендерер: считает кадры, умеет тормозить."""

    def __init__(self, delay: float = 0.0) -> None:
        self.images: list[np.ndarray] = []
        self.delay = delay
        self.lock = threading.Lock()

    def __call__(self, title: str, image: np.ndarray) -> None:
        if self.delay:
            time.sleep(self.delay)
        with self.lock:
            self.images.append(image)


class TestDebugView:
    def test_shows_frames(self):
        renderer = Recorder()
        with DebugView(max_fps=1000, renderer=renderer) as view:
            view.show(np.zeros(SHAPE, np.uint8))
            deadline = time.perf_counter() + 2.0
            while not renderer.images and time.perf_counter() < deadline:
                time.sleep(0.005)
        assert renderer.images

    def test_show_is_cheap_and_never_blocks(self):
        """FR-OBS-2: окно отладки не в цепочке принятия решений.

        show() кладёт кадр в ячейку и возвращается. Если бы оно ждало
        отрисовки, отставание показа стоило бы точности тайминга.
        """
        renderer = Recorder(delay=0.05)  # рендерер заведомо медленнее вызовов
        image = np.zeros(SHAPE, np.uint8)
        with DebugView(max_fps=1000, renderer=renderer) as view:
            started = time.perf_counter()
            for _ in range(1000):
                view.show(image)
            elapsed = time.perf_counter() - started
        assert elapsed < 0.05, f"1000 вызовов show() заняли {elapsed * 1000:.1f} мс"

    def test_drops_frames_instead_of_queueing(self):
        """Отстающий показ обязан терять кадры, а не копить очередь."""
        renderer = Recorder(delay=0.05)
        image = np.zeros(SHAPE, np.uint8)
        with DebugView(max_fps=1000, renderer=renderer) as view:
            for _ in range(200):
                view.show(image)
            time.sleep(0.05)
        assert view.dropped > 0
        assert len(renderer.images) < 200

    def test_disabled_view_does_nothing(self):
        renderer = Recorder()
        view = DebugView(enabled=False, renderer=renderer)
        view.start()
        view.show(np.zeros(SHAPE, np.uint8))
        view.stop()
        assert not renderer.images

    def test_start_is_idempotent(self):
        with DebugView(renderer=Recorder()) as view:
            view.start()
            view.start()
        assert view._thread is None

    def test_broken_renderer_disables_view_without_raising(self):
        """Сборка без GUI не должна ронять прогон: окно — удобство."""

        def explode(title, image):
            raise RuntimeError("нет GUI")

        with DebugView(max_fps=1000, renderer=explode) as view:
            view.show(np.zeros(SHAPE, np.uint8))
            deadline = time.perf_counter() + 2.0
            while view.enabled and time.perf_counter() < deadline:
                time.sleep(0.005)
        assert not view.enabled
