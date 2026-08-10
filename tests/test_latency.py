"""Тесты калибровки задержки (T-11).

Кадры подставные, время подставное — поведение проверяется детерминированно,
без игры и без реального ввода.
"""

from __future__ import annotations

import numpy as np
import pytest

from solver.capture.base import BaseGrabber
from solver.calibration.latency import (
    CalibrationError,
    LatencySample,
    calibrate_latency,
    changed_fraction,
    measure_noise,
    measure_once,
    summarize,
)
from solver.config import Rect

REGION = Rect(0, 0, 40, 40)
SHAPE = (40, 40, 3)


def image(fill: int = 0) -> np.ndarray:
    return np.full(SHAPE, fill, np.uint8)


def noisy(fraction: float, seed: int = 0) -> np.ndarray:
    """Кадр, отличающийся от нулевого в заданной доле пикселей."""
    rng = np.random.default_rng(seed)
    img = image(0)
    count = int(SHAPE[0] * SHAPE[1] * fraction)
    flat = rng.choice(SHAPE[0] * SHAPE[1], size=count, replace=False)
    img.reshape(-1, 3)[flat] = 200
    return img


class FakeGrabber(BaseGrabber):
    """Отдаёт заданные кадры с заданными временами, без задержек."""

    def __init__(self, script: list[tuple[np.ndarray, float]]) -> None:
        super().__init__(REGION)
        self.script = list(script)

    def _grab(self):
        return self.script.pop(0) if self.script else None


class StaticGrabber(BaseGrabber):
    """Бесконечный поток одного и того же кадра: реакции не будет никогда."""

    def __init__(self) -> None:
        super().__init__(REGION)
        self.image = image(0)
        self.t = 100.0

    def _grab(self):
        self.t += 0.001
        return self.image, self.t


class TestChangedFraction:
    def test_identical_frames_give_zero(self):
        assert changed_fraction(image(50), image(50)) == 0.0

    def test_fully_changed_gives_one(self):
        assert changed_fraction(image(0), image(255)) == 1.0

    def test_counts_fraction_not_magnitude(self):
        """FR-LAT-3: доля пикселей, а не абсолютная разность.

        Абсолютная реагирует на любую анимацию фона, и D окажется
        измеренной по чужому движению, а не по нашему вводу.
        """
        assert changed_fraction(image(0), noisy(0.25)) == pytest.approx(0.25, abs=0.02)

    def test_small_delta_is_not_a_change(self):
        """Шум сжатия и дизеринг не должны считаться реакцией."""
        assert changed_fraction(image(100), image(110)) == 0.0


class TestNoise:
    def test_threshold_exceeds_observed_background(self):
        grabber = FakeGrabber([(noisy(0.05, s), 1.0 + s * 0.001) for s in range(20)])
        assert measure_noise(grabber, seconds=0.05, horizon=0.060) > 0.05

    def test_static_background_gives_floor(self):
        grabber = FakeGrabber([(image(30), 1.0 + i * 0.001) for i in range(20)])
        assert measure_noise(grabber, seconds=0.05) == pytest.approx(0.002)

    def test_no_frames_is_an_error(self):
        with pytest.raises(CalibrationError, match="ни одного кадра"):
            measure_noise(FakeGrabber([]), seconds=0.02)

    def test_baseline_is_refreshed_within_the_horizon(self):
        """Регрессия: один эталон на всё окно мерил не шум, а накопленный
        дрейф сцены. В этой миниигре стрелка за секунду обходит треть круга,
        и «шум» выходил 14% вместо доли процента — порог оказывался выше
        полезного сигнала, и отклик ловился уже посреди анимации.
        """
        # Сцена ползёт: полоса сдвигается на пиксель за кадр. Соседние кадры
        # отличаются чуть-чуть, далёкие — сильно. Так же ведёт себя стрелка.
        def sliding(i: int) -> np.ndarray:
            img = image(0)
            img[:, i : i + 10] = 200
            return img

        script = [(sliding(i), 1.0 + i * 0.030) for i in range(30)]
        measured = measure_noise(FakeGrabber(script), seconds=0.5, horizon=0.060)

        # За горизонт 60 мс полоса уезжает на два пикселя — это и есть шум.
        assert measured < 0.35
        # А со старым поведением порог считался бы по всему дрейфу сцены
        # и оказался бы выше любого полезного сигнала.
        assert changed_fraction(sliding(0), sliding(29)) * 3 > 1.0


class TestMeasureOnce:
    def test_delay_is_time_from_send_to_first_changed_frame(self):
        """Время берётся из Frame.t — момента съёмки кадра."""
        sent = {"t": 0.0}

        def action() -> float:
            sent["t"] = 100.0
            return 100.0

        grabber = FakeGrabber([
            (image(0), 99.9),           # эталон, снят до отправки
            (image(0), 100.01),         # изменений нет
            (image(0), 100.03),
            (noisy(0.5), 100.05),       # вот она, реакция
            (noisy(0.5), 100.07),
        ])
        sample = measure_once(grabber, action, threshold=0.05, timeout=1.0)
        assert sample is not None
        assert sample.delay_ms == pytest.approx(50.0, abs=0.001)

    def test_frames_captured_before_the_send_are_ignored(self):
        """Сразу после старта камеры в буфере лежит кадр возрастом до 90 мс.

        Засчитать его — получить отрицательную или абсурдно малую задержку.
        """
        grabber = FakeGrabber([
            (image(0), 99.0),
            (noisy(0.9), 99.5),         # изменение ДО отправки — не наше
            (image(0), 100.02),
            (noisy(0.9), 100.06),
        ])
        sample = measure_once(grabber, lambda: 100.0, threshold=0.05, timeout=1.0)
        assert sample is not None
        assert sample.delay_ms == pytest.approx(60.0, abs=0.001)

    def test_no_reaction_returns_none(self):
        grabber = FakeGrabber([(image(0), 100.0 + i * 0.01) for i in range(30)])
        assert measure_once(grabber, lambda: 100.0, threshold=0.05, timeout=0.05) is None

    def test_blocked_send_returns_none(self):
        """Ввод не ушёл (окно не в фокусе, аварийная остановка) — не замер."""
        grabber = FakeGrabber([(image(0), 100.0), (noisy(0.9), 100.05)])
        assert measure_once(grabber, lambda: None, threshold=0.05, timeout=0.05) is None


class TestSummarize:
    def test_median_and_mad(self):
        samples = [LatencySample(0.0, d / 1000.0) for d in (40, 42, 44, 46, 48)]
        centre, spread = summarize(samples)
        assert centre == pytest.approx(44.0)
        assert spread == pytest.approx(2.0)

    def test_outlier_does_not_move_the_result(self):
        """FR-LAT-2: одна залипшая итерация утащила бы среднее."""
        delays = [44, 44, 45, 45, 46, 900]
        centre, _ = summarize([LatencySample(0.0, d / 1000.0) for d in delays])
        assert centre == pytest.approx(45.0)
        assert centre != pytest.approx(sum(delays) / len(delays))


def scripted_run(delays_ms: list[float]) -> tuple[FakeGrabber, "Sender"]:
    """Грабер и отправитель, согласованные по временам.

    Источник времён свой на каждый прогон: общий на несколько тестов
    рассинхронизировал бы кадры с отправками, и падало бы по таймауту.
    """

    class Sender:
        def __init__(self) -> None:
            self.times = iter([100.0 + i for i in range(len(delays_ms))])

        def __call__(self) -> float:
            return next(self.times)

    script = []
    for i, delay in enumerate(delays_ms):
        t = 100.0 + i
        script.append((image(0), t - 0.001))          # эталон, снят до отправки
        script.append((image(0), t + 0.001))          # ещё не среагировало
        script.append((noisy(0.9), t + delay / 1000.0))
    return FakeGrabber(script), Sender()


class TestCalibration:
    def test_produces_model_with_median_and_mad(self):
        delays = [40, 42, 44, 46, 48] * 4
        grabber, sender = scripted_run(delays)
        model = calibrate_latency(
            grabber, action=sender, samples=len(delays), settle=0.0, threshold=0.05
        )
        assert model.samples == len(delays)
        assert model.median_ms == pytest.approx(44.0, abs=0.1)
        assert model.is_reliable

    def test_wide_spread_warns(self, caplog):
        """FR-LAT-5: разброс важнее самой задержки — её мы компенсируем."""
        delays = [10, 20, 40, 60, 80] * 4
        grabber, sender = scripted_run(delays)
        with caplog.at_level("WARNING"):
            model = calibrate_latency(
                grabber, action=sender, samples=len(delays), settle=0.0, threshold=0.05
            )
        assert not model.is_reliable
        assert any("ненадёжно" in r.message for r in caplog.records)

    def test_no_reaction_is_explained(self):
        """Действие не даёт видимого изменения — об этом надо сказать прямо.

        Именно так провалилась первая попытка проверить S4: Escape
        отправлялся на экране, где он ничего не делает.
        """
        with pytest.raises(CalibrationError, match="реакция не обнаружена"):
            calibrate_latency(
                StaticGrabber(), action=lambda: 100.0, samples=5, settle=0.0,
                threshold=0.05, timeout=0.01,
            )

    def test_silent_grabber_fails_fast_instead_of_hanging(self):
        """Регрессия: ожидание эталонного кадра было без таймаута, и
        замолчавший захват подвешивал калибровку навсегда.
        """
        with pytest.raises(CalibrationError, match="захват молчит"):
            measure_once(FakeGrabber([]), lambda: 100.0, threshold=0.05, timeout=0.05)
