"""Тесты калибровки ROI (T-06).

GUI не проверяется — проверяется арифметика пересчёта, из-за которой ROI
уезжает на пиксель, и обещание не писать снимок экрана на диск.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from solver.calibration.roi import (
    CalibrationError,
    build_profile,
    display_scale,
    reference_rect,
    screen_snapshot,
    selection_to_rect,
)
from solver.config import DOTA_WINDOW, Profile, Rect, RelRect, WindowSpec

MONITOR = Rect(0, 0, 1920, 1080)


class TestDisplayScale:
    def test_large_screenshot_is_shrunk_to_fit(self):
        """Снимок монитора размером с монитор — окно поверх него не влезет."""
        assert display_scale((1920, 1080), (1600, 900)) == pytest.approx(1600 / 1920)

    def test_small_screenshot_is_not_enlarged(self):
        assert display_scale((800, 600), (1600, 900)) == 1.0

    def test_limiting_dimension_wins(self):
        assert display_scale((1000, 2000), (1600, 900)) == pytest.approx(900 / 2000)


class TestSelectionToRect:
    def test_unscaled_selection_maps_one_to_one(self):
        rect = selection_to_rect((100, 50, 320, 320), scale=1.0, origin=MONITOR)
        assert rect == Rect(100, 50, 420, 370)

    def test_scaled_selection_is_restored_to_screen_pixels(self):
        """Выделение делалось на уменьшенной картинке — вернуть надо экранные."""
        scale = 0.5
        rect = selection_to_rect((100, 50, 160, 160), scale=scale, origin=MONITOR)
        assert rect == Rect(200, 100, 520, 420)

    def test_origin_offset_is_added(self):
        rect = selection_to_rect((10, 10, 100, 100), scale=1.0, origin=Rect(300, 200, 800, 700))
        assert rect == Rect(310, 210, 410, 310)

    def test_empty_selection_is_refused(self):
        """Esc в selectROI отдаёт нули — это отмена, а не область в ноль пикселей."""
        with pytest.raises(CalibrationError, match="не выделена"):
            selection_to_rect((0, 0, 0, 0), scale=1.0, origin=MONITOR)

    def test_thin_selection_never_collapses(self):
        rect = selection_to_rect((10, 10, 1, 1), scale=0.1, origin=MONITOR)
        assert rect.width >= 1 and rect.height >= 1


class TestBuildProfile:
    def test_roi_is_stored_relative_to_client(self):
        client = Rect(100, 50, 100 + 1600, 50 + 900)
        roi = Rect(100 + 640, 50 + 290, 100 + 960, 50 + 610)
        profile = build_profile("lockpick", roi, client)
        assert isinstance(profile.roi, RelRect)
        assert profile.roi.left == pytest.approx(640 / 1600)
        assert profile.client_size == (1600, 900)

    def test_roundtrip_back_to_the_same_pixels(self):
        """Выделил — сохранил — разрешил обратно: тот же прямоугольник."""
        client = Rect(140, 58, 140 + 1600, 58 + 900)
        roi = Rect(842, 375, 1162, 695)
        profile = build_profile("p", roi, client)
        assert profile.resolve_roi(client) == roi

    def test_selection_outside_client_is_clamped_with_warning(self, caplog):
        client = Rect(0, 0, 800, 600)
        with caplog.at_level("WARNING"):
            profile = build_profile("p", Rect(700, 500, 1200, 900), client)
        assert any("выходит за клиентскую область" in r.message for r in caplog.records)
        assert client.contains(profile.resolve_roi(client))

    def test_window_spec_is_carried_into_profile(self):
        spec = WindowSpec(process="chrome.exe", title_contains="моя игра")
        profile = build_profile("p", Rect(10, 10, 110, 110), MONITOR, window=spec)
        assert profile.window == spec

    def test_default_target_is_dota(self):
        assert build_profile("p", Rect(10, 10, 110, 110), MONITOR).window == DOTA_WINDOW


class TestSecrecy:
    """FR-SEC-3: полноэкранный снимок на диск не попадает никогда."""

    @pytest.mark.skipif(sys.platform != "win32", reason="захват экрана только Windows")
    def test_snapshot_never_writes_to_disk(self, monkeypatch, tmp_path):
        import cv2

        def explode(*args, **kwargs):
            raise AssertionError("снимок экрана попытались записать на диск")

        monkeypatch.setattr(cv2, "imwrite", explode)
        # Рабочий каталог во временный: любой файл, созданный по пути
        # без директории, окажется здесь и будет виден.
        monkeypatch.chdir(tmp_path)

        image = screen_snapshot(Rect(0, 0, 64, 64))

        assert isinstance(image, np.ndarray)
        assert image.shape == (64, 64, 3)
        assert not list(tmp_path.iterdir()), "после снимка экрана появились файлы"

    def test_profile_carries_no_screen_content(self, tmp_path):
        """В профиль уходят координаты, а не пиксели."""
        profile = build_profile("p", Rect(10, 10, 110, 110), MONITOR)
        text = profile.save(tmp_path / "p.json").read_text("utf-8")
        assert "C:\\" not in text and "Users" not in text


@pytest.mark.skipif(sys.platform != "win32", reason="WinAPI")
class TestReferenceRect:
    def test_falls_back_to_monitor_with_warning(self, caplog):
        """FR-ROI-2: без целевого окна считаем от монитора, но говорим об этом."""
        with caplog.at_level("WARNING"):
            rect, from_window = reference_rect(WindowSpec(process="нет-такого.exe"))
        assert not from_window
        assert rect.left == 0 and rect.top == 0
        assert any("сменит размер" in r.message for r in caplog.records)

    def test_uses_window_client_area_when_present(self):
        rect, from_window = reference_rect(DOTA_WINDOW)
        if not from_window:
            pytest.skip("Dota не запущена")
        assert rect.width > 0 and rect.height > 0


class TestOverwriteProtection:
    def test_existing_profile_is_not_silently_replaced(self, tmp_path):
        """FR-ROI-4: затереть откалиброванный ROI вместе с измеренной
        задержкой легко и обидно.
        """
        from solver.config import ProfileError

        profile = build_profile("p", Rect(10, 10, 110, 110), MONITOR)
        path = profile.save(tmp_path / "p.json")
        with pytest.raises(ProfileError, match="уже существует"):
            profile.save(path)
        assert isinstance(Profile.load(path), Profile)
