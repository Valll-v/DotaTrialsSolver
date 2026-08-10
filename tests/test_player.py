"""Тесты реплея (T-05).

Записи строятся здесь же настоящим рекордером: проверяется не player сам по
себе, а замкнутость пары «записал — прочитал». Ради этого весь стенд и
затевался, поэтому расхождение между ними — худшее, что тут может случиться.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from solver.capture.base import Frame, Grabber
from solver.config import Rect
from solver.recording.format import FRAME_INDEX_NAME, FRAMES_NAME, META_NAME, RecordingError
from solver.recording.player import FAST, REALTIME, RecordingGrabber, open_recording
from solver.recording.recorder import Recorder

REGION = Rect(100, 50, 116, 66)  # 16x16
MONITOR = Rect(0, 0, 1920, 1080)
SHAPE = (REGION.height, REGION.width, 3)


def image(fill: int) -> np.ndarray:
    return np.full(SHAPE, fill % 256, dtype=np.uint8)


def write_recording(directory, frames, events=()) -> None:
    """frames — последовательность (заливка, время, номер)."""
    with Recorder(
        directory, REGION, monitor=MONITOR, grabber="scripted", frame_shape=SHAPE
    ) as recorder:
        for fill, t, index in frames:
            recorder.write(Frame(image(fill), t, index), age_ms=1.0)
        for kind, t in events:
            recorder.event(kind, t=t)


@pytest.fixture
def recording(tmp_path):
    write_recording(tmp_path, [(i, 100.0 + i * 0.01, i) for i in range(10)])
    return tmp_path


class TestRoundtrip:
    def test_satisfies_grabber_protocol(self, recording):
        with open_recording(recording) as player:
            assert isinstance(player, Grabber)

    def test_replays_every_frame_in_order(self, recording):
        with open_recording(recording) as player:
            fills = []
            while not player.exhausted:
                frame = player.grab()
                if frame is not None:
                    fills.append(int(frame.image[0, 0, 0]))
        assert fills == list(range(10))

    def test_frame_time_is_the_recorded_one(self, recording):
        """FR-RPL-3. Подставь сюда текущее время — и оценка скорости на
        реплее будет считать не то, что считала бы вживую.
        """
        with open_recording(recording) as player:
            frame = player.grab()
        assert frame is not None
        assert frame.t == pytest.approx(100.0)
        assert frame.t < time.perf_counter() - 1000 or frame.t == 100.0

    def test_frame_index_is_the_recorded_one(self, tmp_path):
        """Пропуски в нумерации обязаны пережить реплей: ради их видимости
        нумерация и ведётся (FR-REC-7).
        """
        write_recording(tmp_path, [(1, 100.0, 0), (2, 100.1, 7), (3, 100.2, 8)])
        with open_recording(tmp_path) as player:
            indices = []
            while not player.exhausted:
                frame = player.grab()
                if frame is not None:
                    indices.append(frame.index)
        assert indices == [0, 7, 8]

    def test_pixels_survive_the_roundtrip(self, tmp_path):
        original = [np.random.randint(0, 255, SHAPE, dtype=np.uint8) for _ in range(4)]
        with Recorder(
            tmp_path, REGION, monitor=MONITOR, grabber="scripted", frame_shape=SHAPE
        ) as recorder:
            for i, img in enumerate(original):
                recorder.write(Frame(img, 100.0 + i, i))
        with open_recording(tmp_path) as player:
            for i, img in enumerate(original):
                assert np.array_equal(player.frame_at(i).image, img)

    def test_region_comes_from_meta(self, recording):
        with open_recording(recording) as player:
            assert player.region == REGION
            assert player.size == REGION.size

    def test_duplicates_are_not_filtered(self, tmp_path):
        """Реплей воспроизводит запись как есть.

        Отсев повторов у живых граберов включён, у реплея — нет: повтор,
        попавший в запись, часть эталона (критерий S2).
        """
        write_recording(tmp_path, [(5, 100.0, 0), (5, 100.1, 1), (5, 100.2, 2)])
        with open_recording(tmp_path) as player:
            seen = sum(1 for _ in iter(lambda: player.grab(), None))
        assert seen == 3
        assert player.duplicates_skipped == 0


class TestExhaustion:
    def test_exhausted_is_a_separate_signal(self, recording):
        """FR-RPL-4: None означает «кадра пока нет» и в realtime приходит
        постоянно. Смешать его с концом записи — получить вечный цикл.
        """
        with open_recording(recording) as player:
            assert not player.exhausted
            for _ in range(10):
                player.grab()
            assert player.exhausted
            assert player.grab() is None

    def test_reset_rewinds(self, recording):
        with open_recording(recording) as player:
            while not player.exhausted:
                player.grab()
            player.reset()
            assert not player.exhausted
            assert player.grab().image[0, 0, 0] == 0

    def test_empty_recording_is_exhausted_at_once(self, tmp_path):
        write_recording(tmp_path, [])
        with open_recording(tmp_path) as player:
            assert player.exhausted
            assert player.grab() is None


class TestRandomAccess:
    def test_frame_at_matches_sequential_read(self, recording):
        with open_recording(recording) as player:
            direct = player.frame_at(7)
            while player.position < 8:
                player.grab()
        assert int(direct.image[0, 0, 0]) == 7
        assert direct.index == 7

    def test_frame_at_does_not_move_playback(self, recording):
        with open_recording(recording) as player:
            player.frame_at(5)
            assert player.position == 0
            assert player.grab().index == 0

    def test_frame_at_out_of_range_is_explained(self, recording):
        with open_recording(recording) as player:
            with pytest.raises(RecordingError, match="в записи 10 кадров"):
                player.frame_at(10)

    def test_seek(self, recording):
        with open_recording(recording) as player:
            player.seek(8)
            assert player.grab().index == 8
            with pytest.raises(RecordingError, match="вне записи"):
                player.seek(11)


class TestModes:
    def test_fast_mode_does_not_wait(self, recording):
        """20-секундная запись обязана прогоняться за секунды."""
        started = time.perf_counter()
        with open_recording(recording, mode=FAST) as player:
            while not player.exhausted:
                player.grab()
        assert time.perf_counter() - started < 0.05

    def test_realtime_mode_paces_frames(self, recording):
        """Интервалы из frames.jsonl воспроизводятся: 10 кадров по 10 мс."""
        started = time.perf_counter()
        with open_recording(recording, mode=REALTIME) as player:
            while not player.exhausted:
                player.grab()
        elapsed = time.perf_counter() - started
        assert 0.05 < elapsed < 0.4, f"прошло {elapsed:.3f} с вместо ~0.09"

    def test_realtime_returns_none_before_due_time(self, recording):
        with open_recording(recording, mode=REALTIME) as player:
            assert player.grab() is not None  # первый отдаётся сразу
            assert player.grab() is None      # второй ещё не подошёл

    def test_speed_shortens_playback(self, recording):
        started = time.perf_counter()
        with open_recording(recording, mode=REALTIME, speed=10.0) as player:
            while not player.exhausted:
                player.grab()
        assert time.perf_counter() - started < 0.1

    def test_unknown_mode_is_named(self, recording):
        with pytest.raises(RecordingError, match="химера"):
            open_recording(recording, mode="химера")

    def test_non_positive_speed_is_refused(self, recording):
        with pytest.raises(RecordingError, match="положительной"):
            open_recording(recording, speed=0)


class TestMemory:
    def test_frames_are_memory_mapped(self, recording):
        """FR-RPL-1: 20 секунд записи — 600 МБ, читать их целиком нельзя."""
        with open_recording(recording) as player:
            assert isinstance(player.frame_at(0).image, np.memmap)

    def test_replayed_frame_is_read_only(self, recording):
        """Эталон отладки должен ломаться громко, а не портиться молча."""
        with open_recording(recording) as player:
            frame = player.grab()
            with pytest.raises(ValueError):
                frame.image[0, 0, 0] = 42


class TestBrokenRecordings:
    def test_truncated_frames_file_is_detected(self, recording):
        path = recording / FRAMES_NAME
        path.write_bytes(path.read_bytes()[:-100])
        with pytest.raises(RecordingError, match="Запись оборвана"):
            open_recording(recording)

    def test_index_length_mismatch_is_detected(self, recording):
        path = recording / FRAME_INDEX_NAME
        lines = path.read_text("utf-8").splitlines()
        path.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")
        with pytest.raises(RecordingError, match="8 строк"):
            open_recording(recording)

    def test_broken_index_line_is_located(self, recording):
        path = recording / FRAME_INDEX_NAME
        lines = path.read_text("utf-8").splitlines()
        lines[3] = "{ это не json"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(RecordingError, match="строка 4"):
            open_recording(recording)

    def test_missing_meta_is_explained(self, recording):
        (recording / META_NAME).unlink()
        with pytest.raises(RecordingError, match="не была закрыта"):
            open_recording(recording)


class TestEvents:
    def test_events_are_read_back(self, tmp_path):
        write_recording(
            tmp_path,
            [(1, 100.0, 0)],
            events=[("occluded", 100.05), ("visible", 100.09)],
        )
        with open_recording(tmp_path) as player:
            kinds = [e["kind"] for e in player.events()]
        assert kinds == ["occluded", "visible"]

    def test_no_events_file_is_not_an_error(self, recording):
        (recording / "events.jsonl").unlink()
        with open_recording(recording) as player:
            assert player.events() == []
