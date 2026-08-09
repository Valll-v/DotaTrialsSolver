"""Тесты рекордера (T-04).

Экран и Dota не нужны: кадры подаёт подставной грабер.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from solver.capture.base import BaseGrabber, Frame
from solver.config import DOTA_WINDOW, Profile, Rect, RelRect
from solver.recording.format import (
    EVENTS_NAME,
    FRAME_INDEX_NAME,
    FRAMES_NAME,
    META_NAME,
    RecordingError,
    RecordingMeta,
)
from solver.recording.recorder import Recorder, estimate_disk, make_directory, run_recording

REGION = Rect(100, 50, 132, 82)  # 32x32, чтобы файлы были крошечными
MONITOR = Rect(0, 0, 1920, 1080)
CLIENT = Rect(0, 0, 1920, 1080)
SHAPE = (REGION.height, REGION.width, 3)


def image(fill: int) -> np.ndarray:
    return np.full(SHAPE, fill, dtype=np.uint8)


class ScriptedGrabber(BaseGrabber):
    def __init__(self, script):
        super().__init__(REGION)
        self.script = list(script)

    def _grab(self):
        return self.script.pop(0) if self.script else None


def make_recorder(tmp_path, **kwargs) -> Recorder:
    return Recorder(
        tmp_path,
        REGION,
        monitor=MONITOR,
        grabber="scripted",
        frame_shape=SHAPE,
        **kwargs,
    )


class TestRecorderFiles:
    def test_creates_all_four_files(self, tmp_path):
        with make_recorder(tmp_path) as recorder:
            recorder.write(Frame(image(1), 10.0, 0))
        for name in (META_NAME, FRAMES_NAME, FRAME_INDEX_NAME, EVENTS_NAME):
            assert (tmp_path / name).is_file(), name

    def test_frames_are_raw_and_sized_exactly(self, tmp_path):
        """FR-REC-4: без сжатия. Размер файла — арифметика, а не сюрприз."""
        with make_recorder(tmp_path) as recorder:
            for i in range(5):
                recorder.write(Frame(image(i), 10.0 + i, i))
        expected = 5 * SHAPE[0] * SHAPE[1] * SHAPE[2]
        assert (tmp_path / FRAMES_NAME).stat().st_size == expected

    def test_frames_read_back_identical(self, tmp_path):
        """Эталон отладки обязан читаться байт в байт."""
        written = [image(i) for i in range(3)]
        with make_recorder(tmp_path) as recorder:
            for i, img in enumerate(written):
                recorder.write(Frame(img, 10.0 + i, i))
        raw = np.fromfile(tmp_path / FRAMES_NAME, dtype=np.uint8).reshape((3, *SHAPE))
        for original, restored in zip(written, raw):
            assert np.array_equal(original, restored)

    def test_index_has_one_row_per_frame(self, tmp_path):
        with make_recorder(tmp_path) as recorder:
            for i in range(4):
                recorder.write(Frame(image(i), 10.0 + i, i), age_ms=1.5)
        rows = [json.loads(l) for l in (tmp_path / FRAME_INDEX_NAME).read_text("utf-8").splitlines()]
        assert [r["i"] for r in rows] == [0, 1, 2, 3]
        assert all(r["age_ms"] == 1.5 for r in rows)

    def test_frame_index_is_not_renumbered(self, tmp_path):
        """FR-REC-7: пропуски не маскируются.

        Номер берётся из кадра. Если бы рекордер нумеровал сам, потери
        грабера стали бы невидимы — а именно их и надо ловить.
        """
        with make_recorder(tmp_path) as recorder:
            recorder.write(Frame(image(1), 10.0, 0))
            recorder.write(Frame(image(2), 10.5, 7))
        rows = [json.loads(l) for l in (tmp_path / FRAME_INDEX_NAME).read_text("utf-8").splitlines()]
        assert [r["i"] for r in rows] == [0, 7]

    def test_non_contiguous_image_is_written_correctly(self, tmp_path):
        """Срез массива разрывен; писать его как есть — писать мусор."""
        big = np.arange(64 * 64 * 3, dtype=np.uint8).reshape((64, 64, 3))
        view = big[16:48, 16:48, :]
        assert not view.flags["C_CONTIGUOUS"]
        with make_recorder(tmp_path) as recorder:
            recorder.write(Frame(view, 10.0, 0))
        raw = np.fromfile(tmp_path / FRAMES_NAME, dtype=np.uint8).reshape(SHAPE)
        assert np.array_equal(raw, view)


class TestMeta:
    def test_written_on_close(self, tmp_path):
        recorder = make_recorder(tmp_path)
        recorder.write(Frame(image(1), 10.0, 0))
        assert not (tmp_path / META_NAME).exists()
        meta = recorder.close()
        assert meta.frame_count == 1
        assert RecordingMeta.load(tmp_path).frame_count == 1

    def test_written_even_when_loop_raises(self, tmp_path):
        """FR-REC-6: прерванная запись обязана остаться читаемой."""
        with pytest.raises(RuntimeError):
            with make_recorder(tmp_path) as recorder:
                recorder.write(Frame(image(1), 10.0, 0))
                raise RuntimeError("Ctrl+C посреди записи")
        assert RecordingMeta.load(tmp_path).frame_count == 1

    def test_records_clock_link(self, tmp_path):
        """perf_counter не переживает перезапуск — нужна привязка к часам."""
        with make_recorder(tmp_path) as recorder:
            recorder.write(Frame(image(1), 10.0, 0))
        meta = RecordingMeta.load(tmp_path)
        assert meta.perf_at_start > 0
        assert meta.wall_at_start > 1_700_000_000

    def test_profile_adds_window_and_relative_roi(self, tmp_path):
        profile = Profile("lockpick", (1920, 1080), RelRect(0.1, 0.1, 0.9, 0.9))
        with make_recorder(tmp_path, profile=profile, client=CLIENT) as recorder:
            recorder.write(Frame(image(1), 10.0, 0))
        meta = RecordingMeta.load(tmp_path)
        assert meta.profile == "lockpick"
        assert meta.window == DOTA_WINDOW.to_dict()
        assert meta.roi_rel is not None
        # ROI в долях клиентской области, а не в пикселях монитора.
        assert meta.roi_rel[0] == pytest.approx(REGION.left / CLIENT.width)

    def test_no_paths_or_titles_in_meta(self, tmp_path):
        """FR-SEC-2, FR-SEC-8: запись легко приложить к issue."""
        with make_recorder(tmp_path) as recorder:
            recorder.write(Frame(image(1), 10.0, 0))
        text = (tmp_path / META_NAME).read_text("utf-8")
        assert "C:\\" not in text and "/Users/" not in text
        assert "Users" not in text

    def test_missing_meta_is_explained(self, tmp_path):
        with pytest.raises(RecordingError, match="не была закрыта"):
            RecordingMeta.load(tmp_path)

    @pytest.mark.parametrize(
        "field",
        ["version", "created_at", "frame_shape", "dtype", "frame_count", "roi",
         "monitor", "grabber", "perf_at_start", "wall_at_start"],
    )
    def test_missing_field_is_named(self, tmp_path, field):
        """Каждое обязательное поле должно называться по имени.

        Раньше тест выбрасывал из meta.json всё сразу и ждал конкретного
        имени — так проверялся лишь порядок проверок, а не то, что каждое
        поле вообще упомянуто.
        """
        with make_recorder(tmp_path) as recorder:
            recorder.write(Frame(image(1), 10.0, 0))
        data = json.loads((tmp_path / META_NAME).read_text("utf-8"))
        del data[field]
        (tmp_path / META_NAME).write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(RecordingError, match=field):
            RecordingMeta.load(tmp_path)

    def test_unparsable_meta_names_the_file(self, tmp_path):
        (tmp_path / META_NAME).write_text("{ это не json", encoding="utf-8")
        with pytest.raises(RecordingError, match=META_NAME):
            RecordingMeta.load(tmp_path)

    def test_roundtrip_through_dict(self, tmp_path):
        with make_recorder(tmp_path, client=CLIENT, dpi_mode="per-monitor-v2") as recorder:
            recorder.write(Frame(image(1), 10.0, 0))
        meta = RecordingMeta.load(tmp_path)
        assert RecordingMeta.from_dict(meta.to_dict(), "тест") == meta


class TestEvents:
    def test_event_is_written_with_detail(self, tmp_path):
        with make_recorder(tmp_path) as recorder:
            recorder.event("click", t=12.5, button="right", planned_for=12.4)
        row = json.loads((tmp_path / EVENTS_NAME).read_text("utf-8").strip())
        assert row["kind"] == "click"
        assert row["t"] == 12.5
        assert row["detail"]["button"] == "right"

    def test_writing_after_close_raises(self, tmp_path):
        recorder = make_recorder(tmp_path)
        recorder.close()
        with pytest.raises(RecordingError, match="закрыта"):
            recorder.event("note")
        with pytest.raises(RecordingError, match="закрыта"):
            recorder.write(Frame(image(1), 10.0, 0))

    def test_wrong_frame_size_is_refused(self, tmp_path):
        """Смена формы посреди записи сделала бы frames.bin нечитаемым."""
        with make_recorder(tmp_path) as recorder:
            with pytest.raises(RecordingError, match="форма кадра"):
                recorder.write(Frame(np.zeros((8, 8, 3), np.uint8), 10.0, 0))


class TestRunRecording:
    def test_writes_every_frame_and_skips_gaps(self, tmp_path):
        grabber = ScriptedGrabber(
            [(image(0), 1.0), None, (image(1), 1.1), None, None, (image(2), 1.2)]
        )
        with make_recorder(tmp_path) as recorder:
            written = run_recording(grabber, recorder, should_stop=lambda: not grabber.script)
        assert written == 3

    def test_stops_on_hotkey(self, tmp_path):
        grabber = ScriptedGrabber([(image(i), 1.0 + i) for i in range(100)])
        stop = {"now": False}
        with make_recorder(tmp_path) as recorder:
            def should_stop() -> bool:
                if recorder.frame_count >= 5:
                    stop["now"] = True
                return stop["now"]

            run_recording(grabber, recorder, should_stop=should_stop)
        assert RecordingMeta.load(tmp_path).frame_count == 5

    def test_stops_on_deadline(self, tmp_path):
        grabber = ScriptedGrabber([(image(i % 256), 1.0 + i) for i in range(100_000)])
        with make_recorder(tmp_path) as recorder:
            run_recording(grabber, recorder, seconds=0.05)
        assert RecordingMeta.load(tmp_path).frame_count > 0

    def test_occlusion_is_marked_not_fatal(self, tmp_path):
        """Обрывать запись — терять снятое; молчать — писать чужое окно."""
        grabber = ScriptedGrabber([(image(i % 256), 1.0 + i * 0.3) for i in range(40)])
        with make_recorder(tmp_path) as recorder:
            run_recording(
                grabber,
                recorder,
                should_stop=lambda: not grabber.script,
                region_visible=lambda: False,
            )
        events = [json.loads(l) for l in (tmp_path / EVENTS_NAME).read_text("utf-8").splitlines()]
        assert any(e["kind"] == "occluded" for e in events)
        assert RecordingMeta.load(tmp_path).frame_count > 0

    def test_occlusion_event_is_written_once_per_episode(self, tmp_path):
        grabber = ScriptedGrabber([(image(i % 256), 1.0 + i * 0.3) for i in range(40)])
        with make_recorder(tmp_path) as recorder:
            run_recording(
                grabber,
                recorder,
                should_stop=lambda: not grabber.script,
                region_visible=lambda: False,
            )
        events = [json.loads(l) for l in (tmp_path / EVENTS_NAME).read_text("utf-8").splitlines()]
        assert sum(e["kind"] == "occluded" for e in events) == 1


class TestDirectoryAndBudget:
    def test_directory_name_has_timestamp_and_label(self, tmp_path):
        directory = make_directory("Взлом Замка!", root=tmp_path)
        assert directory.is_dir()
        assert directory.name[:8].isdigit()
        # Метка приводится к безопасному виду: каталог попадёт в пути и логи.
        assert " " not in directory.name and "!" not in directory.name

    def test_directory_without_label(self, tmp_path):
        assert make_directory(root=tmp_path).name[:8].isdigit()

    def test_budget_mentions_rate_and_total(self):
        text = estimate_disk((320, 320, 3), fps=200, seconds=20)
        assert "МБ/с" in text and "свободно" in text
