"""Калибровка области миниигры.

Здесь единственное место в проекте, где в кадр попадает весь экран целиком:
ник в Steam, список друзей, чат, посторонние окна, вкладки браузера.
Поэтому полноэкранный снимок живёт только в памяти и на диск не попадает
никогда (FR-SEC-3) — репозиторий публичный, а утёкший скриншот не
отзывается.

Пересчёт координат вынесен в чистые функции: GUI не тестируется, а вот
арифметика, из-за которой ROI поедет на пиксель, — обязана.

Требования: FR-ROI-1..4, FR-SEC-3.
"""

from __future__ import annotations

import logging

import numpy as np

from solver.capture.mss_grabber import MssGrabber
from solver.capture.window import (
    WindowError,
    client_rect_on_screen,
    ensure_dpi_awareness,
    find_window,
    primary_monitor_rect,
)
from solver.config import DOTA_WINDOW, Profile, Rect, RelRect, WindowSpec

log = logging.getLogger(__name__)

MAX_DISPLAY = (1600, 900)


class CalibrationError(Exception):
    """Калибровка не удалась или отменена."""


def screen_snapshot(region: Rect) -> np.ndarray:
    """Снимок области — в память, не на диск (FR-SEC-3).

    Берём mss, а не dxcam: dxcam возвращает None, пока картинка не
    изменилась, и для одиночного снимка это лишняя морока.
    """
    with MssGrabber(region, dedupe=False, idle_sleep=0.0) as grabber:
        frame = grabber.grab()
    if frame is None:
        raise CalibrationError("не удалось снять экран")
    return frame.image


def display_scale(size: tuple[int, int], limit: tuple[int, int] = MAX_DISPLAY) -> float:
    """Во сколько раз уменьшить снимок, чтобы окно выбора влезло в экран.

    Снимок монитора по определению размером с монитор, и окно поверх него
    не помещается. Без уменьшения часть картинки просто недоступна для
    выделения.
    """
    width, height = size
    return min(1.0, limit[0] / width, limit[1] / height)


def selection_to_rect(selection: tuple[int, int, int, int], scale: float, origin: Rect) -> Rect:
    """Выделение в координатах показанной картинки -> экранный прямоугольник.

    scale — во сколько раз картинку уменьшили при показе; origin — где на
    экране лежит её левый верхний угол.
    """
    x, y, width, height = selection
    if width <= 0 or height <= 0:
        # selectROI отдаёт нули и при Esc, и при закрытии окна крестиком.
        raise CalibrationError(
            "область не выделена: протяните рамку левой кнопкой мыши и нажмите Enter"
        )
    left = origin.left + round(x / scale)
    top = origin.top + round(y / scale)
    right = origin.left + round((x + width) / scale)
    bottom = origin.top + round((y + height) / scale)
    return Rect(left, top, max(right, left + 1), max(bottom, top + 1))


def build_profile(
    name: str,
    roi: Rect,
    client: Rect,
    *,
    window: WindowSpec = DOTA_WINDOW,
) -> Profile:
    """Профиль из выделенной области. ROI хранится относительным (FR-CFG-1)."""
    clamped = roi.clamped_to(client)
    if clamped != roi:
        log.warning(
            "выделение %s выходит за клиентскую область %s, прижато к %s",
            roi.region, client.region, clamped.region,
        )
    return Profile(
        name=name,
        client_size=client.size,
        roi=RelRect.from_absolute(clamped, client),
        window=window,
    )


def reference_rect(window: WindowSpec = DOTA_WINDOW) -> tuple[Rect, bool]:
    """От чего считать относительные координаты (FR-ROI-2).

    Клиентская область целевого окна, а если его нет — монитор, о чём
    сообщаем: профиль, снятый от монитора, не переживёт смены размера окна.
    """
    ensure_dpi_awareness()
    hwnd = find_window(window)
    if hwnd is not None:
        try:
            return client_rect_on_screen(hwnd), True
        except WindowError as exc:
            # Свёрнутое окно клиентской области не имеет. Это не повод падать:
            # откатываемся к монитору, как и при отсутствии окна.
            log.warning("окно найдено, но непригодно (%s)", exc)

    log.warning(
        "окно не найдено или свёрнуто (%s): координаты будут считаться от "
        "монитора и перестанут быть верными, если окно сменит размер",
        window.describe(),
    )
    return primary_monitor_rect(), False


def calibrate_roi(
    name: str,
    *,
    window: WindowSpec = DOTA_WINDOW,
    overwrite: bool = False,
    preview: bool = True,
) -> Profile:
    """Выделить область миниигры мышью и сохранить профиль.

    Возвращает сохранённый профиль. Требует GUI: cv2.selectROI открывает
    окно и ждёт человека.
    """
    import cv2

    client, from_window = reference_rect(window)
    monitor = primary_monitor_rect()
    shot = screen_snapshot(monitor)

    scale = display_scale(monitor.size)
    shown = shot if scale == 1.0 else cv2.resize(
        shot, (round(monitor.width * scale), round(monitor.height * scale))
    )

    title = "Protyanite ramku myshyu, zatem Enter. Esc - otmena"
    try:
        _open_on_top(title)
        selection = cv2.selectROI(title, shown, showCrosshair=True, fromCenter=False)
    finally:
        cv2.destroyWindow(title)

    roi = selection_to_rect(tuple(int(v) for v in selection), scale, monitor)  # type: ignore[arg-type]
    profile = build_profile(name, roi, client, window=window)
    resolved = profile.resolve_roi(client)

    log.info(
        "ROI %s (%dx%d), отсчёт от %s",
        resolved.region, resolved.width, resolved.height,
        "клиентской области окна" if from_window else "монитора",
    )

    if preview:
        _show_crop(shot, resolved, monitor)

    path = profile.save(overwrite=overwrite)
    log.info("профиль сохранён: profiles/%s", path.name)
    return profile


def _open_on_top(title: str) -> None:
    """Открыть окно поверх остальных.

    Иначе окно выбора уезжает за полноэкранную игру, и человек его просто
    не находит. Заголовки латиницей: окна OpenCV на Windows рисуют их
    системной кодировкой и кириллицу превращают в кашу.
    """
    import cv2

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    topmost = getattr(cv2, "WND_PROP_TOPMOST", None)
    if topmost is not None:
        cv2.setWindowProperty(title, topmost, 1)


def _show_crop(shot: np.ndarray, roi: Rect, origin: Rect) -> None:
    """Показать вырезанное для подтверждения глазами (FR-ROI-3).

    Снимок остаётся в памяти: на диск не пишем ничего (FR-SEC-3).
    """
    import cv2

    top = roi.top - origin.top
    left = roi.left - origin.left
    crop = shot[top : top + roi.height, left : left + roi.width]
    title = "Vot vybrannyy ROI. Lyubaya klavisha - zakryt"
    try:
        _open_on_top(title)
        cv2.imshow(title, crop)
        cv2.waitKey(0)
    finally:
        cv2.destroyWindow(title)
