"""Целевое окно и экранные координаты.

Ничего специфичного для Dota здесь нет: окно описывается WindowSpec из
профиля. Стенд — захват, запись, тайминг — универсален, привязка к
приложению живёт в данных.

DPI awareness объявляется здесь и объявляется первым делом (FR-WIN-1).
Функции, которым нужна геометрия, вызывают ensure_dpi_awareness() сами —
забыть её нельзя структурно, потому что забытая она не даёт видимых
симптомов: координаты просто уезжают, а ROI молча смотрит мимо.

Требования: FR-WIN-1..5.
"""

from __future__ import annotations

import ctypes
import logging
from ctypes import wintypes

from solver.config import Rect, WindowSpec

log = logging.getLogger(__name__)

_HINT = (
    "Проверьте, что приложение запущено и работает в режиме borderless window "
    "(exclusive fullscreen ломает захват)."
)

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

# DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
_PROCESS_PER_MONITOR_DPI_AWARE = 2
_ERROR_ACCESS_DENIED = 5
_E_ACCESSDENIED = -2147024891  # 0x80070005

_SM_CXSCREEN = 0
_SM_CYSCREEN = 1

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_MAX_PATH_LONG = 32768

_GA_ROOT = 2

user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetDesktopWindow.restype = wintypes.HWND
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.IsIconic.argtypes = [wintypes.HWND]
user32.IsIconic.restype = wintypes.BOOL
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetClientRect.restype = wintypes.BOOL
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
user32.ClientToScreen.restype = wintypes.BOOL
user32.GetSystemMetrics.argtypes = [ctypes.c_int]
user32.GetSystemMetrics.restype = ctypes.c_int
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.WindowFromPoint.argtypes = [wintypes.POINT]
user32.WindowFromPoint.restype = wintypes.HWND
user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetAncestor.restype = wintypes.HWND

kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.LPWSTR,
    ctypes.POINTER(wintypes.DWORD),
]
kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.CloseHandle.restype = wintypes.BOOL

_WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
user32.EnumWindows.argtypes = [_WNDENUMPROC, wintypes.LPARAM]
user32.EnumWindows.restype = wintypes.BOOL


class WindowError(Exception):
    """Окно не найдено или непригодно для захвата."""


_dpi_mode: str | None = None


def ensure_dpi_awareness() -> str:
    """Объявить процесс per-monitor DPI aware. Идемпотентна (FR-WIN-1).

    Без этого при масштабировании дисплея != 100% Windows врёт процессу о
    координатах, и ROI уезжает. Ошибок при этом не возникает — только тихо
    неверные числа, поэтому объявляемся до первого же обращения к геометрии.

    Возвращает достигнутый режим: per-monitor-v2 | per-monitor | system.
    """
    global _dpi_mode
    if _dpi_mode is not None:
        return _dpi_mode

    # Win10 1703+. Отказ с ACCESS_DENIED значит "уже объявлено кем-то" — это успех.
    try:
        if user32.SetProcessDpiAwarenessContext(_PER_MONITOR_AWARE_V2):
            _dpi_mode = "per-monitor-v2"
            return _dpi_mode
        if ctypes.get_last_error() == _ERROR_ACCESS_DENIED:
            _dpi_mode = "per-monitor-v2"
            return _dpi_mode
    except AttributeError:
        pass

    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        hresult = shcore.SetProcessDpiAwareness(_PROCESS_PER_MONITOR_DPI_AWARE)
        if hresult in (0, _E_ACCESSDENIED):
            _dpi_mode = "per-monitor"
            return _dpi_mode
    except (AttributeError, OSError):
        pass

    user32.SetProcessDPIAware()
    _dpi_mode = "system"
    log.warning(
        "доступен только system-wide DPI awareness: при масштабировании != 100%% "
        "на нескольких мониторах координаты могут быть неточны"
    )
    return _dpi_mode


def window_title(hwnd: int) -> str:
    """Заголовок окна.

    Только для поиска и диагностики: в записи и логи заголовки не пишем
    (FR-SEC-8) — репозиторий публичный.
    """
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buffer, length + 1)
    return buffer.value


def process_name(hwnd: int) -> str:
    """Имя исполняемого файла процесса-владельца окна, в нижнем регистре.

    Пустая строка, если процесс недоступен (прав не хватило, окно исчезло).
    """
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return ""

    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(_MAX_PATH_LONG)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return ""
        return buffer.value.rsplit("\\", 1)[-1].lower()
    finally:
        kernel32.CloseHandle(handle)


def matches(hwnd: int, spec: WindowSpec) -> bool:
    """Подходит ли окно под описание. Признаки складываются по И."""
    title = window_title(hwnd)
    if spec.title is not None and title != spec.title:
        return False
    if spec.title_contains is not None and spec.title_contains not in title.lower():
        return False
    # Процесс проверяем последним: OpenProcess дороже чтения заголовка.
    if spec.process is not None and process_name(hwnd) != spec.process:
        return False
    return True


def find_window(spec: WindowSpec) -> int | None:
    """Найти видимое окно, подходящее под описание (FR-WIN-2).

    Опознание идёт по признакам из профиля, и по умолчанию это процесс, а не
    заголовок: совпадение по подстроке в заголовке ловит любое чужое окно с
    похожим названием — например, IDE, открытую на этом же репозитории, — и
    уверенно выдаёт его за цель.
    """
    ensure_dpi_awareness()

    found: list[int] = []

    @_WNDENUMPROC
    def _collect(handle: int, _param: int) -> bool:
        if user32.IsWindowVisible(handle) and matches(handle, spec):
            found.append(int(handle))
        return True

    user32.EnumWindows(_collect, 0)
    if not found:
        return None
    # У процесса игры бывают служебные окна без заголовка — берём титульное.
    titled = [h for h in found if window_title(h)]
    return (titled or found)[0]


def require_window(spec: WindowSpec) -> int:
    """Окно или понятная ошибка вместо чёрных кадров (FR-WIN-5)."""
    hwnd = find_window(spec)
    if hwnd is None:
        raise WindowError(f"окно не найдено ({spec.describe()}). {_HINT}")
    if is_minimized(hwnd):
        raise WindowError(f"окно свёрнуто ({spec.describe()}) — захватывать нечего.")
    return hwnd


def client_rect_on_screen(hwnd: int) -> Rect:
    """Клиентская область окна в экранных координатах (FR-WIN-3).

    Именно клиентская, а не оконная: иначе ROI поедет от рамки и заголовка,
    и профиль перестанет переноситься между режимами окна.
    """
    ensure_dpi_awareness()

    if is_minimized(hwnd):
        raise WindowError("окно свёрнуто: клиентская область неопределена.")

    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise WindowError(f"GetClientRect не удалась (код {ctypes.get_last_error()}). {_HINT}")

    origin = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        raise WindowError(f"ClientToScreen не удалась (код {ctypes.get_last_error()}). {_HINT}")

    if rect.right <= 0 or rect.bottom <= 0:
        raise WindowError(f"клиентская область пуста ({rect.right}x{rect.bottom}). {_HINT}")

    return Rect(origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom)


def is_foreground(hwnd: int) -> bool:
    """На переднем ли плане окно (FR-WIN-4).

    Ввод не отправляется, если нет: синтетический клик уйдёт в чужое окно.
    """
    return int(user32.GetForegroundWindow()) == int(hwnd)


def is_minimized(hwnd: int) -> bool:
    return bool(user32.IsIconic(hwnd))


def top_window_at(x: int, y: int) -> int:
    """Верхнее окно верхнего уровня в точке экрана. 0, если его нет."""
    handle = user32.WindowFromPoint(wintypes.POINT(x, y))
    if not handle:
        return 0
    root = user32.GetAncestor(handle, _GA_ROOT)
    return int(root or handle)


def occluding_points(hwnd: int, region: Rect) -> list[tuple[int, int]]:
    """Точки области, где сверху оказалось чужое окно.

    Захватывается область экрана, а не содержимое окна (FR-WIN-6), поэтому
    перекрытие означает, что в кадр попадёт посторонняя картинка — молча,
    без единой ошибки. Проверять через фокус недостаточно: в оконном режиме
    окно может быть не в фокусе и при этом прекрасно видно, а может быть
    формально видимым и наглухо закрытым браузером.

    Проверяются углы (с отступом внутрь) и центр: этого хватает, чтобы
    поймать типовое перекрытие, и это стоит микросекунды.
    """
    left, top = region.left + 1, region.top + 1
    right, bottom = region.right - 2, region.bottom - 2
    cx, cy = region.center
    probes = [(left, top), (right, top), (left, bottom), (right, bottom), (cx, cy)]
    return [(x, y) for x, y in probes if top_window_at(x, y) != hwnd]


def is_region_visible(hwnd: int, region: Rect) -> bool:
    """Видна ли область целиком (в пределах контрольных точек)."""
    return not occluding_points(hwnd, region)


def require_visible_region(hwnd: int, region: Rect) -> None:
    """Отказать, если область перекрыта, вместо записи чужого окна."""
    blocked = occluding_points(hwnd, region)
    if not blocked:
        return
    culprit = top_window_at(*blocked[0])
    raise WindowError(
        f"область {region.region} перекрыта другим окном "
        f"(процесс {process_name(culprit) or 'неизвестен'}): в кадр попадёт оно, а не цель. "
        f"Уберите перекрывающее окно или выведите целевое на передний план."
    )


def primary_monitor_rect() -> Rect:
    """Прямоугольник основного монитора.

    Запасной отсчёт для калибровки ROI, когда целевое окно не найдено
    (FR-ROI-2).
    """
    ensure_dpi_awareness()
    return Rect(0, 0, user32.GetSystemMetrics(_SM_CXSCREEN), user32.GetSystemMetrics(_SM_CYSCREEN))


def describe_window(spec: WindowSpec) -> str:
    """Строка для диагностики: найдено ли окно и пригодно ли оно к захвату."""
    hwnd = find_window(spec)
    if hwnd is None:
        return f"окно не найдено ({spec.describe()})"
    client = client_rect_on_screen(hwnd)
    state = "на переднем плане" if is_foreground(hwnd) else "не в фокусе"
    return (
        f"клиентская область {client.width}x{client.height} "
        f"в ({client.left}, {client.top}), {state}"
    )
