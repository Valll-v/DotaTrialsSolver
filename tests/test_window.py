"""Тесты окна и DPI (T-02).

Запущенная Dota не нужна: проверяется всё, что можно проверить без неё.
Что остаётся ручной проверкой на стенде — в критериях готовности T-02.
"""

from __future__ import annotations

import ctypes
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="WinAPI")

from solver.capture.window import (  # noqa: E402 - после skipif
    WindowError,
    client_rect_on_screen,
    ensure_dpi_awareness,
    find_window,
    is_minimized,
    is_region_visible,
    matches,
    occluding_points,
    primary_monitor_rect,
    process_name,
    require_visible_region,
    require_window,
    top_window_at,
    window_title,
)
from solver.config import DOTA_WINDOW, Rect, WindowSpec  # noqa: E402


def desktop_hwnd() -> int:
    user32 = ctypes.WinDLL("user32")
    user32.GetDesktopWindow.restype = ctypes.c_void_p
    return int(user32.GetDesktopWindow())


def shell_hwnd() -> int:
    """Окно оболочки: в отличие от рабочего стола, его процесс читается."""
    user32 = ctypes.WinDLL("user32")
    user32.GetShellWindow.restype = ctypes.c_void_p
    return int(user32.GetShellWindow())


@pytest.fixture
def known_window() -> tuple[int, str]:
    """Окно, у которого имя процесса заведомо доступно."""
    hwnd = shell_hwnd()
    if not hwnd or not process_name(hwnd):
        pytest.skip("нет окна с читаемым процессом")
    return hwnd, process_name(hwnd)


class TestDpiAwareness:
    def test_returns_known_mode(self):
        assert ensure_dpi_awareness() in {"per-monitor-v2", "per-monitor", "system"}

    def test_idempotent(self):
        """Повторный вызов не падает: WinAPI на второй раз отвечает отказом."""
        first = ensure_dpi_awareness()
        assert ensure_dpi_awareness() == first
        assert ensure_dpi_awareness() == first

    def test_per_monitor_v2_on_this_stand(self):
        """Win10 1703+ обязана давать v2; деградация здесь означала бы проблему."""
        assert ensure_dpi_awareness() == "per-monitor-v2"


class TestScreenGeometry:
    def test_primary_monitor_is_plausible(self):
        rect = primary_monitor_rect()
        assert rect.left == 0 and rect.top == 0
        assert rect.width >= 640 and rect.height >= 480

    def test_desktop_client_area_matches_primary_monitor(self):
        """Клиентская область рабочего стола — это и есть основной монитор.

        Заодно проверяет связку GetClientRect + ClientToScreen на настоящем
        окне, без запущенной Dota.
        """
        assert client_rect_on_screen(desktop_hwnd()) == primary_monitor_rect()

    def test_client_rect_returns_rect_type(self):
        assert isinstance(client_rect_on_screen(desktop_hwnd()), Rect)


class TestFindWindow:
    def test_find_does_not_raise(self):
        """Приложение может быть и не запущено — это не ошибка, а None."""
        hwnd = find_window(DOTA_WINDOW)
        assert hwnd is None or isinstance(hwnd, int)

    def test_missing_window_message_mentions_borderless(self):
        """FR-WIN-5: подсказка вместо чёрных кадров."""
        spec = WindowSpec(process="совершенно-точно-нет-такого.exe")
        with pytest.raises(WindowError, match="borderless"):
            require_window(spec)

    def test_error_names_what_was_looked_for(self):
        spec = WindowSpec(process="нет.exe", title_contains="химера")
        with pytest.raises(WindowError, match="химера"):
            require_window(spec)

    def test_found_window_really_belongs_to_the_target(self):
        """Регрессия: опознание по подстроке "dota" в заголовке ловило окно
        IDE, открытой на этом репозитории, и выдавало его за игру. Признак —
        процесс-владелец.
        """
        hwnd = find_window(DOTA_WINDOW)
        if hwnd is None:
            pytest.skip("Dota не запущена")
        assert process_name(hwnd) == DOTA_WINDOW.process

    def test_foreign_process_never_matches(self, known_window):
        """Та же регрессия с другой стороны: чужое окно цели не соответствует,
        как бы ни назывался его заголовок.
        """
        hwnd, _ = known_window
        assert not matches(hwnd, DOTA_WINDOW)

    def test_criteria_are_combined_with_and(self, known_window):
        hwnd, proc = known_window
        assert matches(hwnd, WindowSpec(process=proc))
        # Тот же процесс, но заведомо чужой заголовок — уже не совпадение.
        assert not matches(hwnd, WindowSpec(process=proc, title="заведомо не тот заголовок"))
        assert not matches(hwnd, WindowSpec(process=proc, title_contains="химера"))

    def test_window_title_is_string(self):
        assert isinstance(window_title(desktop_hwnd()), str)

    def test_desktop_is_not_minimized(self):
        assert is_minimized(desktop_hwnd()) is False


class TestOcclusion:
    """FR-WIN-6a: перекрытие области — внятный отказ, а не запись чужого окна."""

    def test_desktop_region_is_occluded_by_whatever_is_on_top(self):
        """Рабочий стол закрыт хоть чем-нибудь — иначе экран был бы пуст."""
        region = Rect(0, 0, 200, 200)
        assert not is_region_visible(desktop_hwnd(), region)

    def test_occluding_points_lists_offenders(self):
        blocked = occluding_points(desktop_hwnd(), Rect(0, 0, 200, 200))
        assert blocked
        assert all(isinstance(p, tuple) and len(p) == 2 for p in blocked)

    def test_error_names_the_culprit_process(self):
        with pytest.raises(WindowError, match="перекрыта"):
            require_visible_region(desktop_hwnd(), Rect(0, 0, 200, 200))

    def test_top_window_at_returns_a_root_window(self):
        """WindowFromPoint отдаёт дочернее окно — нас интересует верхнего уровня."""
        hwnd = top_window_at(10, 10)
        assert hwnd == 0 or isinstance(hwnd, int)

    def test_visible_region_passes_for_the_window_on_top(self):
        hwnd = top_window_at(*primary_monitor_rect().center)
        if not hwnd:
            pytest.skip("в центре экрана нет окна")
        cx, cy = primary_monitor_rect().center
        assert is_region_visible(hwnd, Rect(cx - 20, cy - 20, cx + 20, cy + 20))


class TestProcessName:
    def test_reads_executable_name(self, known_window):
        _, name = known_window
        assert name.endswith(".exe")
        assert name == name.lower()

    def test_bogus_handle_gives_empty_name(self):
        """Недоступный процесс — пустая строка, а не исключение."""
        assert process_name(0xDEAD) == ""

    def test_unreadable_process_gives_empty_name(self):
        """У окна рабочего стола процесс не открывается — и это нормально."""
        assert process_name(desktop_hwnd()) == ""


class TestErrors:
    def test_bogus_handle_gives_window_error(self):
        """Мусорный handle — WindowError, а не исключение из глубин ctypes."""
        with pytest.raises(WindowError):
            client_rect_on_screen(0xDEAD)
