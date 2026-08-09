"""Тесты граберов (T-03).

Обвязка BaseGrabber проверяется на подставном источнике — без экрана и без
Dota. Настоящие граберы проверяются на реальном экране, но не требуют, чтобы
на нём было что-то конкретное.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pytest

from solver.capture.base import (
    BaseGrabber,
    DuplicateFilter,
    Frame,
    Grabber,
    GrabberError,
    open_grabber,
)
from solver.config import Rect

REGION = Rect(0, 0, 200, 200)


def make_image(fill: int) -> np.ndarray:
    return np.full((REGION.height, REGION.width, 3), fill, dtype=np.uint8)


class ScriptedGrabber(BaseGrabber):
    """Отдаёт заранее заданную последовательность кадров и пропусков."""

    def __init__(self, script: list[tuple[np.ndarray, float] | None]) -> None:
        super().__init__(REGION)
        self.script = list(script)
        self.closes = 0

    def _grab(self):
        return self.script.pop(0) if self.script else None

    def _close(self) -> None:
        self.closes += 1


class TestBaseGrabber:
    def test_satisfies_protocol(self):
        assert isinstance(ScriptedGrabber([]), Grabber)

    def test_size_comes_from_region(self):
        assert ScriptedGrabber([]).size == (200, 200)

    def test_index_counts_only_real_frames(self):
        """Пропуск не должен сдвигать нумерацию: по сплошным номерам и
        реальным временам в записи видно, где кадры терялись (FR-REC-7).
        """
        grabber = ScriptedGrabber(
            [(make_image(1), 10.0), None, (make_image(2), 10.5), None, (make_image(3), 11.0)]
        )
        indices = []
        for _ in range(5):
            frame = grabber.grab()
            if frame is not None:
                indices.append(frame.index)
        assert indices == [0, 1, 2]

    def test_frame_carries_capture_time(self):
        grabber = ScriptedGrabber([(make_image(7), 123.456)])
        frame = grabber.grab()
        assert isinstance(frame, Frame)
        assert frame.t == 123.456
        assert frame.image[0, 0, 0] == 7

    def test_none_when_exhausted(self):
        assert ScriptedGrabber([]).grab() is None

    def test_close_is_idempotent(self):
        grabber = ScriptedGrabber([])
        grabber.close()
        grabber.close()
        assert grabber.closes == 1
        assert grabber.closed

    def test_grab_after_close_raises(self):
        grabber = ScriptedGrabber([(make_image(1), 1.0)])
        grabber.close()
        with pytest.raises(GrabberError, match="закрыт"):
            grabber.grab()

    def test_context_manager_closes(self):
        with ScriptedGrabber([]) as grabber:
            assert not grabber.closed
        assert grabber.closed

    def test_unknown_kind_is_named(self):
        with pytest.raises(GrabberError, match="химера"):
            open_grabber("химера", REGION)


class TestDuplicateFilter:
    """Логика отсева проверяется без экрана: она не должна зависеть от того,
    происходит ли сейчас что-нибудь в окне.
    """

    def test_first_frame_is_never_duplicate(self):
        assert not DuplicateFilter().is_duplicate(make_image(1))

    def test_identical_frame_is_duplicate(self):
        f = DuplicateFilter()
        f.accept(make_image(1))
        assert f.is_duplicate(make_image(1))

    def test_single_changed_pixel_is_enough(self):
        """Стрелка сдвигается на пиксель — это уже новый кадр."""
        first = make_image(1)
        f = DuplicateFilter()
        f.accept(first)
        moved = first.copy()
        moved[100, 100, 0] = 2
        assert not f.is_duplicate(moved)

    def test_compares_against_last_accepted_not_last_seen(self):
        """Между двумя одинаковыми кадрами мог мелькнуть отвергнутый повтор —
        точкой отсчёта остаётся последний принятый.
        """
        f = DuplicateFilter()
        f.accept(make_image(1))
        assert f.is_duplicate(make_image(1))
        assert f.is_duplicate(make_image(1))
        assert not f.is_duplicate(make_image(2))

    def test_counts_skipped(self):
        f = DuplicateFilter()
        f.accept(make_image(1))
        f.is_duplicate(make_image(1))
        f.is_duplicate(make_image(1))
        f.is_duplicate(make_image(2))
        assert f.skipped == 2


pytestmark_win = pytest.mark.skipif(sys.platform != "win32", reason="захват экрана только Windows")


def poll(grabber: BaseGrabber, seconds: float = 3.0) -> Frame | None:
    """Дождаться кадра. None здесь штатен: на статичном экране DXGI молчит."""
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        frame = grabber.grab()
        if frame is not None:
            return frame
        time.sleep(0.002)
    return None


@pytestmark_win
class TestMssGrabber:
    def test_returns_bgr_frame_of_requested_size(self):
        with open_grabber("mss", REGION) as grabber:
            before = time.perf_counter()
            frame = grabber.grab()
            after = time.perf_counter()
        assert frame is not None
        assert frame.image.shape == (REGION.height, REGION.width, 3)
        assert frame.image.dtype == np.uint8
        assert before <= frame.t <= after

    def test_array_is_contiguous(self):
        """Дальше кадр уходит в cv2 и на диск — разрывов быть не должно."""
        with open_grabber("mss", REGION) as grabber:
            frame = grabber.grab()
        assert frame is not None
        assert frame.image.flags["C_CONTIGUOUS"]

    def test_warns_about_time_precision(self, caplog):
        """FR-CAP-6: худшая точность времени должна быть заявлена явно."""
        with caplog.at_level("WARNING"):
            open_grabber("mss", REGION).close()
        assert any("время кадра приблизительное" in r.message for r in caplog.records)


@pytestmark_win
class TestDxcamGrabber:
    def test_returns_bgr_frame_of_requested_size(self):
        with open_grabber("dxcam", REGION) as grabber:
            frame = poll(grabber)
        if frame is None:
            pytest.skip("экран статичен: DXGI не произвёл ни одного кадра")
        assert frame.image.shape == (REGION.height, REGION.width, 3)
        assert frame.image.dtype == np.uint8

    def test_capture_time_is_in_the_past_and_recent(self):
        """FR-CAP-2: t — момент съёмки, он раньше получения и недалеко от него."""
        with open_grabber("dxcam", REGION) as grabber:
            frame = poll(grabber)
            now = time.perf_counter()
        if frame is None:
            pytest.skip("экран статичен")
        assert frame.t <= now
        assert now - frame.t < 1.0

    def test_frame_survives_next_grab(self):
        """Кадр отдаётся копией: zero-copy view пережил бы следующий вызов
        буфера и молча подменил бы данные под уже отданным кадром.
        """
        with open_grabber("dxcam", REGION) as grabber:
            first = poll(grabber)
            if first is None:
                pytest.skip("экран статичен")
            snapshot = first.image.copy()
            poll(grabber, seconds=1.0)
        assert np.array_equal(first.image, snapshot)

    def test_consecutive_frames_are_never_identical(self):
        """Дубликат — не новый кадр.

        latest_frame_time отражает внутренний цикл dxcam, а не смену
        картинки: на 60 Гц замерено 205 к/с, из них 70% побайтно те же.
        Наружу они уходить не должны — иначе МНК получит одинаковый угол на
        разных временах и решит, что движения нет.
        """
        frames = []
        with open_grabber("dxcam", REGION) as grabber:
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline and len(frames) < 30:
                frame = grabber.grab()
                if frame is not None:
                    frames.append(frame.image)
        if len(frames) < 2:
            pytest.skip("экран статичен: сравнивать нечего")
        repeats = sum(np.array_equal(a, b) for a, b in zip(frames, frames[1:]))
        assert repeats == 0, f"{repeats} повторов подряд из {len(frames) - 1}"

    def test_duplicates_are_counted_for_the_summary(self):
        with open_grabber("dxcam", REGION) as grabber:
            deadline = time.perf_counter() + 2.0
            got = 0
            while time.perf_counter() < deadline and got < 30:
                if grabber.grab() is not None:
                    got += 1
            skipped = grabber.duplicates_skipped
        if got < 2:
            pytest.skip("экран статичен")
        assert skipped > 0, "на 60 Гц дубликаты обязаны быть — отсев не работает"

    def test_dedupe_can_be_disabled(self):
        with open_grabber("dxcam", REGION, dedupe=False) as grabber:
            poll(grabber)
            assert grabber.duplicates_skipped == 0

    def test_large_roi_warns_about_dedupe_cost(self, caplog):
        with caplog.at_level("WARNING"):
            open_grabber("dxcam", Rect(0, 0, 1600, 900)).close()
        assert any("дубликатов обойдётся" in r.message for r in caplog.records)

    def test_region_outside_monitor_is_clamped(self, caplog):
        huge = Rect(0, 0, 99999, 99999)
        with caplog.at_level("WARNING"):
            with open_grabber("dxcam", huge) as grabber:
                assert grabber.region.width < 99999
        assert any("прижат" in r.message for r in caplog.records)

    def test_no_new_frame_returns_none_not_error(self):
        """FR-CAP-3: отсутствие кадра — штатный путь.

        Два вызова подряд быстрее периода кадра: второй обязан вернуть None,
        а не ждать и не падать.
        """
        with open_grabber("dxcam", REGION) as grabber:
            if poll(grabber) is None:
                pytest.skip("экран статичен")
            assert grabber.grab() is None

    def test_idle_grab_yields_to_capture_thread(self):
        """Регрессия: цикл опроса без yield отбирал GIL у потока захвата
        dxcam и ронял частоту с 50 к/с до 11. Пустой grab() обязан уступать
        управление сам — надеяться на дисциплину вызывающего нельзя.
        """
        idle = 0.004
        with open_grabber("dxcam", REGION, idle_sleep=idle) as grabber:
            if poll(grabber) is None:
                pytest.skip("экран статичен")
            started = time.perf_counter()
            assert grabber.grab() is None
            elapsed = time.perf_counter() - started
        assert elapsed >= idle * 0.5, "пустой grab() вернулся мгновенно, не уступив GIL"


@pytestmark_win
def test_both_grabbers_agree_on_format():
    """Переключение --grabber не должно ничего менять ниже по цепочке."""
    with open_grabber("mss", REGION) as mss_grabber:
        mss_frame = mss_grabber.grab()
    with open_grabber("dxcam", REGION) as dxcam_grabber:
        dxcam_frame = poll(dxcam_grabber)
    if mss_frame is None or dxcam_frame is None:
        pytest.skip("не удалось получить кадр обоими граберами")
    assert mss_frame.image.shape == dxcam_frame.image.shape
    assert mss_frame.image.dtype == dxcam_frame.image.dtype
