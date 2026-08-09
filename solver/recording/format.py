"""Формат каталога записи. Общий для рекордера и реплея.

    recordings/<YYYYmmdd-HHMMSS>-<label>/
      meta.json      параметры сессии
      frames.bin     сырые кадры подряд, uint8 BGR, без заголовка
      frames.jsonl   по строке на кадр
      events.jsonl   отправленный ввод и заметки солвера

Кадры пишутся сырыми, без сжатия: запись — эталон для отладки детектора, и
артефакты кодека сделали бы отладку недостоверной (FR-REC-4). Заголовка у
frames.bin нет, форма лежит в meta.json — число кадров заранее неизвестно, а
формат .npy требует shape в заголовке.

Требования: FR-REC-1..3, FR-SEC-2.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

META_NAME = "meta.json"
FRAMES_NAME = "frames.bin"
FRAME_INDEX_NAME = "frames.jsonl"
EVENTS_NAME = "events.jsonl"


class RecordingError(Exception):
    """Запись не читается, неполна или противоречива."""


@dataclass(frozen=True, slots=True)
class RecordingMeta:
    """Всё, что нужно, чтобы прочитать запись и понять, чем она снята.

    Абсолютных путей, имени пользователя и заголовков окон здесь нет и быть
    не должно (FR-SEC-2, FR-SEC-8): репозиторий публичный, а запись легко
    приложить к issue.
    """

    version: str
    created_at: str
    frame_shape: tuple[int, int, int]
    dtype: str
    frame_count: int
    roi: tuple[int, int, int, int]
    monitor: tuple[int, int, int, int]
    grabber: str
    # Привязка шкал: perf_counter монотонен, но не переживает перезапуск.
    # Пара значений позволяет соотнести времена кадров со стенными часами.
    perf_at_start: float
    wall_at_start: float
    roi_rel: tuple[float, float, float, float] | None = None
    client: tuple[int, int, int, int] | None = None
    window: dict[str, str] | None = None
    profile: str | None = None
    dpi_mode: str | None = None

    @property
    def bytes_per_frame(self) -> int:
        height, width, channels = self.frame_shape
        return height * width * channels

    @property
    def duration_hint(self) -> str:
        return f"{self.frame_count} кадров, {self.frame_count * self.bytes_per_frame / 1e6:.1f} МБ"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "version": self.version,
            "created_at": self.created_at,
            "frame_shape": list(self.frame_shape),
            "dtype": self.dtype,
            "frame_count": self.frame_count,
            "roi": list(self.roi),
            "monitor": list(self.monitor),
            "grabber": self.grabber,
            "perf_at_start": self.perf_at_start,
            "wall_at_start": self.wall_at_start,
        }
        if self.roi_rel is not None:
            data["roi_rel"] = list(self.roi_rel)
        if self.client is not None:
            data["client"] = list(self.client)
        if self.window is not None:
            data["window"] = self.window
        if self.profile is not None:
            data["profile"] = self.profile
        if self.dpi_mode is not None:
            data["dpi_mode"] = self.dpi_mode
        return data

    @classmethod
    def from_dict(cls, data: Any, source: str) -> RecordingMeta:
        if not isinstance(data, dict):
            raise RecordingError(f"{source}: ожидался объект JSON")

        def need(key: str) -> Any:
            if key not in data:
                raise RecordingError(f"{source}: отсутствует обязательное поле '{key}'")
            return data[key]

        shape = need("frame_shape")
        if not isinstance(shape, list) or len(shape) != 3:
            raise RecordingError(f"{source}: поле 'frame_shape' должно быть [h, w, c]")

        def quad(key: str, value: Any) -> tuple[Any, Any, Any, Any]:
            if not isinstance(value, list) or len(value) != 4:
                raise RecordingError(f"{source}: поле '{key}' должно быть из четырёх чисел")
            return tuple(value)  # type: ignore[return-value]

        return cls(
            version=str(need("version")),
            created_at=str(need("created_at")),
            frame_shape=(int(shape[0]), int(shape[1]), int(shape[2])),
            dtype=str(need("dtype")),
            frame_count=int(need("frame_count")),
            roi=quad("roi", need("roi")),
            monitor=quad("monitor", need("monitor")),
            grabber=str(need("grabber")),
            perf_at_start=float(need("perf_at_start")),
            wall_at_start=float(need("wall_at_start")),
            roi_rel=quad("roi_rel", data["roi_rel"]) if "roi_rel" in data else None,
            client=quad("client", data["client"]) if "client" in data else None,
            window=data.get("window"),
            profile=data.get("profile"),
            dpi_mode=data.get("dpi_mode"),
        )

    def save(self, directory: Path) -> Path:
        path = directory / META_NAME
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, directory: Path) -> RecordingMeta:
        path = directory / META_NAME
        if not path.is_file():
            raise RecordingError(
                f"{directory.name}: нет {META_NAME} — запись не была закрыта корректно"
            )
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RecordingError(f"{directory.name}/{META_NAME}: не разбирается как JSON: {exc.msg}") from exc
        return cls.from_dict(raw, source=f"{directory.name}/{META_NAME}")
