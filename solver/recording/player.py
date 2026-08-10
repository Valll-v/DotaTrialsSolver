"""Воспроизведение записи как источника кадров.

RecordingGrabber реализует тот же Grabber, что и живой захват, поэтому
детекторы и солверы не знают, откуда пришёл кадр. Это переносит цикл
отладки с «запусти Dota, дойди до миниигры, посмотри» на «прогони файл за
две секунды» — то, ради чего вся эта абстракция и заведена.

Требования: FR-RPL-1..5.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from solver.capture.base import BaseGrabber, Frame
from solver.config import Rect
from solver.recording.format import (
    EVENTS_NAME,
    FRAME_INDEX_NAME,
    FRAMES_NAME,
    RecordingError,
    RecordingMeta,
)

log = logging.getLogger(__name__)

REALTIME = "realtime"
FAST = "fast"


class RecordingGrabber(BaseGrabber):
    """Кадры из каталога записи.

    Отсев дубликатов здесь выключен намеренно: реплей обязан воспроизводить
    запись как есть. Повтор картинки, попавший в запись, — часть эталона, и
    прятать его нельзя, иначе прогон перестанет соответствовать живому
    (FR-RPL-3, критерий S2).
    """

    def __init__(
        self,
        directory: Path,
        *,
        mode: str = FAST,
        speed: float = 1.0,
    ) -> None:
        if mode not in (REALTIME, FAST):
            raise RecordingError(f"неизвестный режим реплея: {mode!r}; доступны {REALTIME}, {FAST}")
        if speed <= 0:
            raise RecordingError(f"скорость должна быть положительной, получено {speed}")

        self.directory = Path(directory)
        self.meta = RecordingMeta.load(self.directory)
        self.mode = mode
        self.speed = speed

        super().__init__(Rect(*self.meta.roi), dedupe=False, idle_sleep=0.0)

        self._rows = self._load_index()
        self._frames = self._map_frames()
        self._position = 0
        self._playback_started: float | None = None
        self._first_t = float(self._rows[0]["t"]) if self._rows else 0.0
        self._last_index = 0

    # --- чтение каталога -------------------------------------------------

    def _load_index(self) -> list[dict]:
        path = self.directory / FRAME_INDEX_NAME
        if not path.is_file():
            raise RecordingError(f"{self.directory.name}: нет {FRAME_INDEX_NAME}")
        rows = []
        for number, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RecordingError(
                    f"{self.directory.name}/{FRAME_INDEX_NAME}: строка {number} не разбирается: {exc.msg}"
                ) from exc
        if len(rows) != self.meta.frame_count:
            raise RecordingError(
                f"{self.directory.name}: в {FRAME_INDEX_NAME} {len(rows)} строк, "
                f"а в meta.json заявлено {self.meta.frame_count} кадров"
            )
        return rows

    def _map_frames(self) -> np.ndarray | None:
        if self.meta.frame_count == 0:
            return None

        path = self.directory / FRAMES_NAME
        if not path.is_file():
            raise RecordingError(f"{self.directory.name}: нет {FRAMES_NAME}")

        expected = self.meta.frame_count * self.meta.bytes_per_frame
        actual = path.stat().st_size
        if actual != expected:
            raise RecordingError(
                f"{self.directory.name}/{FRAMES_NAME}: {actual} байт вместо {expected} "
                f"({self.meta.frame_count} кадров по {self.meta.bytes_per_frame}). "
                f"Запись оборвана или meta.json не от неё."
            )

        # memmap, а не чтение целиком: 20 секунд записи — это 600 МБ.
        # Массив read-only, и это к лучшему — попытка дорисовать поверх
        # эталона свалится с ошибкой, а не испортит его молча.
        return np.memmap(
            path,
            dtype=np.dtype(self.meta.dtype),
            mode="r",
            shape=(self.meta.frame_count, *self.meta.frame_shape),
        )

    # --- состояние -------------------------------------------------------

    @property
    def frame_count(self) -> int:
        return self.meta.frame_count

    @property
    def position(self) -> int:
        """Номер следующего кадра в записи."""
        return self._position

    @property
    def exhausted(self) -> bool:
        """Запись кончилась.

        Отдельный признак, а не None: None означает «кадра пока нет» и в
        realtime-режиме возвращается постоянно. Смешать эти состояния —
        значит получить вечный цикл в конце файла (FR-RPL-4).
        """
        return self._position >= self.meta.frame_count

    def reset(self) -> None:
        self._position = 0
        self._playback_started = None

    def seek(self, position: int) -> None:
        if not 0 <= position <= self.meta.frame_count:
            raise RecordingError(
                f"позиция {position} вне записи из {self.meta.frame_count} кадров"
            )
        self._position = position
        self._playback_started = None

    # --- доступ ----------------------------------------------------------

    def frame_at(self, position: int) -> Frame:
        """Кадр по позиции в записи, не сдвигая воспроизведение (FR-RPL-5).

        Нужен голден-тестам: «на кадре 137 угол ≈ 42°».
        """
        if not 0 <= position < self.meta.frame_count:
            raise RecordingError(
                f"кадра {position} нет: в записи {self.meta.frame_count} кадров"
            )
        if self._frames is None:
            raise RecordingError("реплей закрыт")
        row = self._rows[position]
        return Frame(image=self._frames[position], t=float(row["t"]), index=int(row["i"]))

    def events(self) -> list[dict]:
        """События записи: отправленный ввод, потеря видимости, заметки."""
        path = self.directory / EVENTS_NAME
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]

    def _grab(self) -> tuple[np.ndarray, float] | None:
        if self.exhausted:
            return None

        row = self._rows[self._position]
        recorded_t = float(row["t"])

        if self.mode == REALTIME:
            now = time.perf_counter()
            if self._playback_started is None:
                self._playback_started = now
            due = self._playback_started + (recorded_t - self._first_t) / self.speed
            if now < due:
                time.sleep(min(due - now, 0.002))
                return None

        if self._frames is None:
            raise RecordingError("реплей закрыт")
        self._last_index = int(row["i"])
        self._position += 1
        # Время — записанное, а не текущее (FR-RPL-3). Подставь сюда
        # perf_counter момента чтения — и оценка скорости на реплее будет
        # считать не то, что считала бы вживую, то есть отладка станет
        # враньём.
        return self._frames[self._position - 1], recorded_t

    def _index_for(self) -> int:
        return self._last_index

    def _close(self) -> None:
        self._frames = None


def open_recording(directory: Path | str, **kwargs) -> RecordingGrabber:
    return RecordingGrabber(Path(directory), **kwargs)
