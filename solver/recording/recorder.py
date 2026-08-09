"""Запись сессии на диск.

Запись — эталон для отладки детектора, поэтому кадры пишутся сырыми, а
пропуски не маскируются: сплошная нумерация и реальные времена — то самое,
ради чего всё пишется (FR-REC-4, FR-REC-7).

Требования: FR-REC-1..7, FR-SEC-2, FR-WIN-6a.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from solver import __version__
from solver.capture.base import BaseGrabber, Frame
from solver.config import RECORDINGS_DIR, Profile, Rect
from solver.recording.format import (
    EVENTS_NAME,
    FRAME_INDEX_NAME,
    FRAMES_NAME,
    RecordingError,
    RecordingMeta,
)

log = logging.getLogger(__name__)

_LABEL_ALLOWED = re.compile(r"[^a-z0-9-]+")


def make_directory(label: str = "", root: Path | None = None) -> Path:
    """Каталог для новой записи: <YYYYmmdd-HHMMSS>-<label>."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    clean = _LABEL_ALLOWED.sub("-", label.strip().lower()).strip("-")
    name = f"{stamp}-{clean}" if clean else stamp
    directory = (root or RECORDINGS_DIR) / name
    directory.mkdir(parents=True, exist_ok=False)
    return directory


class Recorder:
    """Пишет кадры, их времена и события в каталог записи.

    meta.json дописывается в close(), который вызывается в finally: запись,
    прерванная с клавиатуры, обязана остаться читаемой (FR-REC-6).
    """

    def __init__(
        self,
        directory: Path,
        region: Rect,
        *,
        monitor: Rect,
        grabber: str,
        frame_shape: tuple[int, int, int],
        dtype: str = "uint8",
        client: Rect | None = None,
        profile: Profile | None = None,
        dpi_mode: str | None = None,
    ) -> None:
        self.directory = directory
        self.region = region
        self._frames = (directory / FRAMES_NAME).open("wb")
        self._index = (directory / FRAME_INDEX_NAME).open("w", encoding="utf-8")
        self._events = (directory / EVENTS_NAME).open("w", encoding="utf-8")
        self._count = 0
        self._closed = False
        self._expected_nbytes = frame_shape[0] * frame_shape[1] * frame_shape[2]

        self._meta_fields: dict[str, Any] = {
            "version": __version__,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "frame_shape": frame_shape,
            "dtype": dtype,
            "roi": region.region,
            "monitor": monitor.region,
            "grabber": grabber,
            "perf_at_start": time.perf_counter(),
            "wall_at_start": time.time(),
            "client": client.region if client is not None else None,
            "roi_rel": None,
            "window": None,
            "profile": None,
            "dpi_mode": dpi_mode,
        }
        if profile is not None:
            self._meta_fields["profile"] = profile.name
            self._meta_fields["window"] = profile.window.to_dict()
            if client is not None:
                from solver.config import RelRect

                self._meta_fields["roi_rel"] = RelRect.from_absolute(region, client).as_list()

    @property
    def frame_count(self) -> int:
        return self._count

    def write(self, frame: Frame, age_ms: float | None = None) -> None:
        """Записать кадр и его время.

        Номер берётся из кадра, а не из счётчика записи: если грабер что-то
        пропустил, это должно быть видно в записи, а не заглажено.
        """
        if self._closed:
            raise RecordingError("запись закрыта")

        image = frame.image
        if image.nbytes != self._expected_nbytes:
            raise RecordingError(
                f"кадр {frame.index}: ожидалось {self._expected_nbytes} байт, "
                f"получено {image.nbytes} — форма кадра изменилась посреди записи"
            )
        # tobytes() у неразрывного массива копирует один раз; у разрывного
        # он же и приведёт его в порядок. Молча писать мусор нельзя.
        self._frames.write(np.ascontiguousarray(image).tobytes())

        row: dict[str, Any] = {"i": frame.index, "t": round(frame.t, 6)}
        if age_ms is not None:
            row["age_ms"] = round(age_ms, 3)
        self._index.write(json.dumps(row) + "\n")
        self._count += 1

    def event(self, kind: str, t: float | None = None, **detail: Any) -> None:
        """Отметить событие: отправленный ввод, потерю фокуса, заметку.

        Пишется и при записи, и при работе солвера — чтобы на реплее была
        видна причинно-следственная связь (FR-REC-5).
        """
        if self._closed:
            raise RecordingError("запись закрыта")
        row = {"t": round(t if t is not None else time.perf_counter(), 6), "kind": kind}
        if detail:
            row["detail"] = detail
        self._events.write(json.dumps(row, ensure_ascii=False) + "\n")

    def close(self) -> RecordingMeta:
        """Закрыть файлы и дописать meta.json. Идемпотентно."""
        if self._closed:
            return RecordingMeta.load(self.directory)
        self._closed = True
        try:
            self._frames.close()
            self._index.close()
            self._events.close()
        finally:
            fields = dict(self._meta_fields)
            fields["frame_count"] = self._count
            meta = RecordingMeta(
                version=fields["version"],
                created_at=fields["created_at"],
                frame_shape=tuple(fields["frame_shape"]),  # type: ignore[arg-type]
                dtype=fields["dtype"],
                frame_count=self._count,
                roi=fields["roi"],
                monitor=fields["monitor"],
                grabber=fields["grabber"],
                perf_at_start=fields["perf_at_start"],
                wall_at_start=fields["wall_at_start"],
                roi_rel=tuple(fields["roi_rel"]) if fields["roi_rel"] else None,  # type: ignore[arg-type]
                client=fields["client"],
                window=fields["window"],
                profile=fields["profile"],
                dpi_mode=fields["dpi_mode"],
            )
            meta.save(self.directory)
        return meta

    def __enter__(self) -> Recorder:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def estimate_disk(frame_shape: tuple[int, int, int], fps: float, seconds: float | None) -> str:
    """Прикинуть расход диска и предупредить заранее (FR-REC-4).

    Сырая запись съедает десятки мегабайт в секунду, и узнавать об этом по
    кончившемуся месту — плохой способ.
    """
    per_frame = frame_shape[0] * frame_shape[1] * frame_shape[2]
    per_second = per_frame * fps
    text = f"кадр {per_frame / 1024:.0f} КБ, при {fps:.0f} к/с это {per_second / 1e6:.1f} МБ/с"
    if seconds:
        total = per_second * seconds
        free = shutil.disk_usage(RECORDINGS_DIR.parent).free
        text += f", за {seconds:.0f} с ≈ {total / 1e6:.0f} МБ (свободно {free / 1e9:.1f} ГБ)"
        if total > free * 0.5:
            log.warning("запись займёт больше половины свободного места на диске")
    return text


def run_recording(
    grabber: BaseGrabber,
    recorder: Recorder,
    *,
    seconds: float | None = None,
    should_stop: Callable[[], bool] | None = None,
    region_visible: Callable[[], bool] | None = None,
) -> int:
    """Основной цикл записи. Возвращает число записанных кадров.

    Перекрытие области не обрывает запись, а помечается событием и
    предупреждением: обрывать — значит терять уже снятое, а молчать нельзя,
    потому что дальше в кадрах будет чужое окно (FR-WIN-6a).
    """
    deadline = time.perf_counter() + seconds if seconds else None
    warned_occluded = False
    checked_at = 0.0

    while True:
        now = time.perf_counter()
        if deadline is not None and now >= deadline:
            break
        if should_stop is not None and should_stop():
            log.info("остановка по горячей клавише")
            break

        frame = grabber.grab()
        if frame is None:
            continue

        recorder.write(frame, age_ms=(time.perf_counter() - frame.t) * 1000.0)

        # Проверять перекрытие на каждом кадре незачем: окна так быстро не
        # ездят, а WindowFromPoint хоть и дёшев, но не бесплатен.
        if region_visible is not None and now - checked_at > 0.25:
            checked_at = now
            if not region_visible():
                if not warned_occluded:
                    warned_occluded = True
                    log.warning("область перекрыта: дальше в кадрах будет чужое окно")
                    recorder.event("occluded", t=frame.t, frame=frame.index)
            elif warned_occluded:
                warned_occluded = False
                log.info("область снова видна")
                recorder.event("visible", t=frame.t, frame=frame.index)

    return recorder.frame_count
