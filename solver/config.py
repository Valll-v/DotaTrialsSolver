"""Координаты и профиль стенда.

Профиль отвечает на два вопроса: где на экране миниигра и какова сквозная
задержка этой машины. ROI хранится только в относительных координатах
клиентской области (FR-CFG-1) — абсолютные пиксели привязали бы профиль
к одному разрешению.

Требования: FR-CFG-1..5, FR-SEC-2.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = PROJECT_ROOT / "profiles"
RECORDINGS_DIR = PROJECT_ROOT / "recordings"

# Порог разброса задержки, выше которого попадание в узкое окно ненадёжно
# (FR-LAT-5). Держим здесь, чтобы калибровка и солвер судили по одному числу.
LATENCY_MAD_WARN_MS = 15.0


class ProfileError(Exception):
    """Профиль не читается, неполон или противоречив."""


@dataclass(frozen=True, slots=True)
class Rect:
    """Прямоугольник в абсолютных пикселях экрана, полуоткрытый: [left, right)."""

    left: int
    top: int
    right: int
    bottom: int

    def __post_init__(self) -> None:
        if self.right <= self.left or self.bottom <= self.top:
            raise ValueError(
                f"вырожденный прямоугольник: {self.left, self.top, self.right, self.bottom}"
            )

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def size(self) -> tuple[int, int]:
        """(width, height)."""
        return self.width, self.height

    @property
    def center(self) -> tuple[int, int]:
        return self.left + self.width // 2, self.top + self.height // 2

    @property
    def region(self) -> tuple[int, int, int, int]:
        """Регион в форме, которую ждут dxcam и mss-обёртка."""
        return self.left, self.top, self.right, self.bottom

    @classmethod
    def from_xywh(cls, x: int, y: int, width: int, height: int) -> Rect:
        return cls(int(x), int(y), int(x) + int(width), int(y) + int(height))

    def clamped_to(self, bounds: Rect) -> Rect:
        """Прижать к границам bounds, сохранив непустоту.

        Регион, вылезающий за экран, dxcam не примет, поэтому прижимаем молча,
        а не падаем: калибровка на границе экрана — законный случай.
        """
        left = min(max(self.left, bounds.left), bounds.right - 1)
        top = min(max(self.top, bounds.top), bounds.bottom - 1)
        right = max(min(self.right, bounds.right), left + 1)
        bottom = max(min(self.bottom, bounds.bottom), top + 1)
        return Rect(left, top, right, bottom)

    def contains(self, other: Rect) -> bool:
        return (
            other.left >= self.left
            and other.top >= self.top
            and other.right <= self.right
            and other.bottom <= self.bottom
        )


@dataclass(frozen=True, slots=True)
class RelRect:
    """Прямоугольник в долях клиентской области (0..1).

    Именно это хранится в профиле: при смене разрешения ROI не надо
    перекалибровывать.
    """

    left: float
    top: float
    right: float
    bottom: float

    def __post_init__(self) -> None:
        for name in ("left", "top", "right", "bottom"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name}={value!r} вне диапазона 0..1")
        if self.right <= self.left or self.bottom <= self.top:
            raise ValueError(
                f"вырожденный относительный прямоугольник: "
                f"{self.left, self.top, self.right, self.bottom}"
            )

    def resolve(self, client: Rect) -> Rect:
        """Абсолютные экранные координаты для данной клиентской области.

        Округление к целым пикселям и прижатие к границам client (FR-CFG-3):
        дробный или вылезающий регион захват не примет.
        """
        left = client.left + round(self.left * client.width)
        top = client.top + round(self.top * client.height)
        right = client.left + round(self.right * client.width)
        bottom = client.top + round(self.bottom * client.height)
        # Округление могло схлопнуть тонкий ROI в ноль ширины — не даём.
        right = max(right, left + 1)
        bottom = max(bottom, top + 1)
        return Rect(left, top, right, bottom).clamped_to(client)

    @classmethod
    def from_absolute(cls, roi: Rect, client: Rect) -> RelRect:
        """Обратный пересчёт. Вместе с resolve даёт точный round-trip."""
        roi = roi.clamped_to(client)
        return cls(
            left=(roi.left - client.left) / client.width,
            top=(roi.top - client.top) / client.height,
            right=(roi.right - client.left) / client.width,
            bottom=(roi.bottom - client.top) / client.height,
        )

    def as_list(self) -> list[float]:
        return [self.left, self.top, self.right, self.bottom]


@dataclass(frozen=True, slots=True)
class WindowSpec:
    """Как опознать целевое окно.

    Захват, запись, планировщик и тайминг ни к какой конкретной игре не
    привязаны — вся привязка живёт здесь, в данных профиля.

    Признаки складываются по И. Опознание по процессу надёжнее всего:
    совпадение по заголовку ловит чужое окно, у которого проект или вкладка
    называются похоже. Заголовок нужен там, где процесс неразличим —
    например, игра в браузере.
    """

    process: str | None = None
    title: str | None = None
    title_contains: str | None = None

    def __post_init__(self) -> None:
        if not (self.process or self.title or self.title_contains):
            raise ValueError("нужен хотя бы один признак: process, title или title_contains")
        if self.process:
            object.__setattr__(self, "process", self.process.lower())
        if self.title_contains:
            object.__setattr__(self, "title_contains", self.title_contains.lower())

    def describe(self) -> str:
        parts = []
        if self.process:
            parts.append(f"процесс {self.process}")
        if self.title:
            parts.append(f"заголовок '{self.title}'")
        if self.title_contains:
            parts.append(f"заголовок содержит '{self.title_contains}'")
        return ", ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in (
            ("process", self.process),
            ("title", self.title),
            ("title_contains", self.title_contains),
        ) if v is not None}

    @classmethod
    def from_dict(cls, data: Any, source: str) -> WindowSpec:
        if not isinstance(data, dict):
            raise ProfileError(f"{source}: поле 'window' должно быть объектом")
        unknown = set(data) - {"process", "title", "title_contains"}
        if unknown:
            raise ProfileError(f"{source}/window: неизвестные поля: {', '.join(sorted(unknown))}")
        for key, value in data.items():
            if not isinstance(value, str):
                raise ProfileError(f"{source}/window: поле '{key}' должно быть строкой")
        try:
            return cls(**data)
        except ValueError as exc:
            raise ProfileError(f"{source}/window: {exc}") from exc


# Цель по умолчанию. Опознаём по процессу, а не по заголовку: заголовок
# Valve может изменить, и он же совпадает с посторонними окнами.
DOTA_WINDOW = WindowSpec(process="dota2.exe")


@dataclass(frozen=True, slots=True)
class DialSpec:
    """Геометрия циферблата в долях размера ROI.

    Хранится в профиле, а не вычисляется на каждом запуске: оценка по
    движению зависит от того, что успело произойти за секунды наблюдения, и
    из трёх живых калибровок верной выходила одна. Считаем один раз по
    записи, проверяем глазами и переиспользуем.
    """

    center_x: float
    center_y: float
    inner: float
    outer: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.inner < self.outer <= 1.0:
            raise ValueError(f"кольцо {self.inner}..{self.outer} вне диапазона 0..1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "center_x": self.center_x,
            "center_y": self.center_y,
            "inner": self.inner,
            "outer": self.outer,
        }

    @classmethod
    def from_dict(cls, data: Any, source: str) -> DialSpec:
        if not isinstance(data, dict):
            raise ProfileError(f"{source}: поле 'dial' должно быть объектом")
        try:
            return cls(**{key: float(data[key]) for key in ("center_x", "center_y", "inner", "outer")})
        except KeyError as exc:
            raise ProfileError(f"{source}/dial: отсутствует поле {exc}") from exc
        except ValueError as exc:
            raise ProfileError(f"{source}/dial: {exc}") from exc


@dataclass(frozen=True, slots=True)
class LatencyModel:
    """Сквозная задержка стенда, измеренная calibrate-latency.

    Медиана и MAD, а не среднее и сигма: распределение с выбросами, одна
    залипшая итерация утащила бы среднее (FR-LAT-2).
    """

    median_ms: float
    mad_ms: float
    samples: int
    measured_at: str

    @property
    def seconds(self) -> float:
        """Задержка в секундах — в этом виде её вычитает солвер."""
        return self.median_ms / 1000.0

    @property
    def is_reliable(self) -> bool:
        return self.mad_ms <= LATENCY_MAD_WARN_MS

    @classmethod
    def now(cls, median_ms: float, mad_ms: float, samples: int) -> LatencyModel:
        return cls(
            median_ms=median_ms,
            mad_ms=mad_ms,
            samples=samples,
            measured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "median_ms": self.median_ms,
            "mad_ms": self.mad_ms,
            "samples": self.samples,
            "measured_at": self.measured_at,
        }


@dataclass(slots=True)
class Profile:
    """Профиль стенда: ROI миниигры и задержка машины.

    Абсолютных путей и имени пользователя тут нет и быть не должно
    (FR-SEC-2) — репозиторий публичный, профиль легко приложить к issue.
    """

    name: str
    client_size: tuple[int, int]
    roi: RelRect
    window: WindowSpec = DOTA_WINDOW
    dial: DialSpec | None = None
    latency: LatencyModel | None = None

    def resolve_roi(self, client: Rect) -> Rect:
        return self.roi.resolve(client)

    def require_latency(self) -> LatencyModel:
        """Задержка, без которой предсказание не имеет смысла (FR-CFG-4)."""
        if self.latency is None:
            raise ProfileError(
                f"в профиле '{self.name}' нет измеренной задержки. "
                f"Запустите: main.py calibrate-latency --profile {self.name}"
            )
        return self.latency

    # --- сериализация ---------------------------------------------------

    @staticmethod
    def path_for(name: str) -> Path:
        return PROFILES_DIR / f"{name}.json"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.name,
            "client_size": list(self.client_size),
            "roi_rel": self.roi.as_list(),
            "window": self.window.to_dict(),
        }
        if self.dial is not None:
            data["dial"] = self.dial.to_dict()
        if self.latency is not None:
            data["latency"] = self.latency.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Any, source: str = "<память>") -> Profile:
        if not isinstance(data, dict):
            raise ProfileError(f"{source}: ожидался объект JSON, получено {type(data).__name__}")

        name = _field(data, "name", str, source)
        client_size = _field(data, "client_size", list, source)
        if len(client_size) != 2 or not all(isinstance(v, int) for v in client_size):
            raise ProfileError(f"{source}: поле 'client_size' должно быть [ширина, высота] в целых")

        roi_rel = _field(data, "roi_rel", list, source)
        if len(roi_rel) != 4 or not all(isinstance(v, (int, float)) for v in roi_rel):
            raise ProfileError(f"{source}: поле 'roi_rel' должно быть [left, top, right, bottom]")
        try:
            roi = RelRect(*(float(v) for v in roi_rel))
        except ValueError as exc:
            raise ProfileError(f"{source}: поле 'roi_rel' некорректно: {exc}") from exc

        # Профиль без секции window нацелен на Dota — так было до того, как
        # цель стала настраиваемой, и старые профили должны читаться.
        window = DOTA_WINDOW
        if (raw_window := data.get("window")) is not None:
            window = WindowSpec.from_dict(raw_window, source)

        dial = DialSpec.from_dict(data["dial"], source) if data.get("dial") else None

        latency: LatencyModel | None = None
        if (raw := data.get("latency")) is not None:
            if not isinstance(raw, dict):
                raise ProfileError(f"{source}: поле 'latency' должно быть объектом")
            latency = LatencyModel(
                median_ms=float(_field(raw, "median_ms", (int, float), f"{source}/latency")),
                mad_ms=float(_field(raw, "mad_ms", (int, float), f"{source}/latency")),
                samples=int(_field(raw, "samples", int, f"{source}/latency")),
                measured_at=_field(raw, "measured_at", str, f"{source}/latency"),
            )

        return cls(
            name=name,
            client_size=(client_size[0], client_size[1]),
            roi=roi,
            window=window,
            dial=dial,
            latency=latency,
        )

    @classmethod
    def load(cls, name_or_path: str | Path) -> Profile:
        path = Path(name_or_path)
        if path.suffix != ".json":
            path = cls.path_for(str(name_or_path))
        rel = _display_path(path)
        if not path.is_file():
            raise ProfileError(
                f"профиль не найден: {rel}. "
                f"Запустите: main.py calibrate-roi --profile {path.stem}"
            )
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ProfileError(f"{rel}: не разбирается как JSON (строка {exc.lineno}): {exc.msg}") from exc
        return cls.from_dict(raw, source=rel)

    def save(self, path: Path | None = None, *, overwrite: bool = False) -> Path:
        """Записать профиль. Перезапись только явная (FR-ROI-4).

        Затереть откалиброванный ROI вместе с измеренной задержкой легко
        и обидно, поэтому по умолчанию отказываем.
        """
        path = path or self.path_for(self.name)
        if path.exists() and not overwrite:
            raise ProfileError(
                f"профиль уже существует: {_display_path(path)}. "
                f"Перезапись — только с явным подтверждением."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path


def _field(data: dict[str, Any], key: str, expected: type | tuple[type, ...], source: str) -> Any:
    """Достать поле с внятной ошибкой вместо KeyError/TypeError (FR-CFG-5)."""
    if key not in data:
        raise ProfileError(f"{source}: отсутствует обязательное поле '{key}'")
    value = data[key]
    # bool — подкласс int, и молча пройти как samples или размер не должен.
    if isinstance(value, bool) or not isinstance(value, expected):
        names = expected.__name__ if isinstance(expected, type) else "/".join(t.__name__ for t in expected)
        raise ProfileError(
            f"{source}: поле '{key}' ожидалось типа {names}, получено {type(value).__name__}"
        )
    return value


def _display_path(path: Path) -> str:
    """Путь для сообщений — относительный, без имени пользователя (FR-SEC-2)."""
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return path.name
