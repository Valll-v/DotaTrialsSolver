"""Тесты координат и профиля (T-01, FR-TST-3).

Windows-специфики здесь нет: гоняется где угодно, Dota не нужна.
"""

from __future__ import annotations

import json
import os

import pytest

from solver.config import (
    DOTA_WINDOW,
    PROJECT_ROOT,
    LatencyModel,
    Profile,
    ProfileError,
    Rect,
    RelRect,
    WindowSpec,
    _display_path,
)

# Клиентские области: от нуля, со смещением окна и нестандартного размера.
CLIENTS = [
    Rect(0, 0, 1920, 1080),
    Rect(100, 50, 100 + 1920, 50 + 1080),
    Rect(7, 3, 7 + 1279, 3 + 721),
    Rect(0, 0, 2560, 1440),
]


def rois_for(client: Rect) -> list[Rect]:
    """Наборы ROI, включая краевые случаи из критериев готовности T-01."""
    left, top, right, bottom = client.region
    return [
        Rect.from_xywh(left + 800, top + 400, 320, 320),      # обычный
        Rect(left, top, left + 1, top + 1),                    # 1 пиксель в углу
        Rect(right - 1, bottom - 1, right, bottom),            # 1 пиксель в дальнем углу
        Rect(left, top, right, bottom),                        # вся клиентская область
        Rect(right - 320, top, right, top + 320),              # прижат к правому краю
        Rect(left, bottom - 200, left + 200, bottom),          # прижат к нижнему краю
    ]


class TestRect:
    def test_derived_values(self):
        r = Rect.from_xywh(10, 20, 300, 200)
        assert r.region == (10, 20, 310, 220)
        assert r.size == (300, 200)
        assert r.center == (160, 120)

    @pytest.mark.parametrize(
        "args",
        [(10, 10, 10, 20), (10, 10, 20, 10), (10, 10, 5, 20)],
    )
    def test_degenerate_rejected(self, args):
        with pytest.raises(ValueError):
            Rect(*args)

    def test_clamped_stays_non_empty(self):
        bounds = Rect(0, 0, 100, 100)
        # Полностью за границей — прижимается, но не вырождается.
        clamped = Rect(500, 500, 600, 600).clamped_to(bounds)
        assert bounds.contains(clamped)
        assert clamped.width >= 1 and clamped.height >= 1

    def test_clamped_trims_overflow(self):
        bounds = Rect(0, 0, 100, 100)
        assert Rect(-10, -10, 50, 50).clamped_to(bounds) == Rect(0, 0, 50, 50)
        assert Rect(50, 50, 150, 150).clamped_to(bounds) == Rect(50, 50, 100, 100)


class TestRelRect:
    @pytest.mark.parametrize("client", CLIENTS, ids=lambda c: f"{c.width}x{c.height}@{c.left},{c.top}")
    def test_roundtrip_is_exact(self, client: Rect):
        """abs -> rel -> abs обязан совпадать до пикселя.

        На этом держится FR-CFG-1: хранить относительные координаты можно
        только если пересчёт не теряет пиксели.
        """
        for roi in rois_for(client):
            restored = RelRect.from_absolute(roi, client).resolve(client)
            assert restored == roi, f"ROI {roi.region} не пережил round-trip в {client.region}"

    @pytest.mark.parametrize("client", CLIENTS, ids=lambda c: f"{c.width}x{c.height}")
    def test_resolve_stays_inside_client(self, client: Rect):
        for roi in rois_for(client):
            resolved = RelRect.from_absolute(roi, client).resolve(client)
            assert client.contains(resolved)

    def test_resolve_scales_to_other_resolution(self):
        """Тот же профиль на другом разрешении — ROI пропорционально смещается."""
        rel = RelRect.from_absolute(Rect(480, 270, 1440, 810), Rect(0, 0, 1920, 1080))
        assert rel.resolve(Rect(0, 0, 2560, 1440)) == Rect(640, 360, 1920, 1080)

    def test_thin_roi_never_collapses(self):
        """Округление вниз не должно схлопнуть ROI в нулевую ширину."""
        rel = RelRect(0.5, 0.5, 0.5001, 0.5001)
        resolved = rel.resolve(Rect(0, 0, 100, 100))
        assert resolved.width >= 1 and resolved.height >= 1

    @pytest.mark.parametrize(
        "args",
        [(-0.1, 0.0, 0.5, 0.5), (0.0, 0.0, 1.5, 0.5), (0.5, 0.0, 0.5, 0.5), (0.5, 0.5, 0.4, 0.9)],
    )
    def test_invalid_rejected(self, args):
        with pytest.raises(ValueError):
            RelRect(*args)


class TestProfileRoundtrip:
    def test_save_load_without_latency(self, tmp_path):
        profile = Profile(
            name="lockpick",
            client_size=(1920, 1080),
            roi=RelRect(0.42, 0.38, 0.58, 0.62),
        )
        path = profile.save(tmp_path / "lockpick.json")
        loaded = Profile.load(path)
        assert loaded == profile
        assert loaded.latency is None

    def test_save_load_with_latency(self, tmp_path):
        profile = Profile(
            name="lockpick",
            client_size=(1920, 1080),
            roi=RelRect(0.42, 0.38, 0.58, 0.62),
            latency=LatencyModel.now(median_ms=47.3, mad_ms=3.1, samples=20),
        )
        loaded = Profile.load(profile.save(tmp_path / "p.json"))
        assert loaded == profile
        assert loaded.latency is not None
        assert loaded.latency.seconds == pytest.approx(0.0473)
        assert loaded.latency.is_reliable

    def test_save_refuses_silent_overwrite(self, tmp_path):
        profile = Profile("p", (1920, 1080), RelRect(0.1, 0.1, 0.9, 0.9))
        path = profile.save(tmp_path / "p.json")
        with pytest.raises(ProfileError, match="уже существует"):
            profile.save(path)
        profile.save(path, overwrite=True)  # явное подтверждение — можно

    def test_profile_json_has_no_absolute_paths(self, tmp_path):
        """FR-SEC-2: в профиле нечему выдать машину и пользователя."""
        profile = Profile("p", (1920, 1080), RelRect(0.1, 0.1, 0.9, 0.9))
        path = profile.save(tmp_path / "p.json")
        content = path.read_text(encoding="utf-8")
        assert "C:\\" not in content and "/Users/" not in content
        assert set(json.loads(content)) <= {"name", "client_size", "roi_rel", "window", "latency"}


class TestWindowSpec:
    """Цель настраиваемая: стенд универсален, привязка живёт в профиле."""

    def test_needs_at_least_one_criterion(self):
        with pytest.raises(ValueError, match="хотя бы один признак"):
            WindowSpec()

    def test_process_and_substring_are_case_insensitive(self):
        spec = WindowSpec(process="Dota2.EXE", title_contains="Trials")
        assert spec.process == "dota2.exe"
        assert spec.title_contains == "trials"

    def test_exact_title_keeps_case(self):
        """Заголовок сравнивается точно — регистр значим."""
        assert WindowSpec(title="Dota 2").title == "Dota 2"

    def test_default_target_is_identified_by_process(self):
        """Именно процессом, а не заголовком: заголовок ловит чужие окна."""
        assert DOTA_WINDOW.process == "dota2.exe"
        assert DOTA_WINDOW.title is None and DOTA_WINDOW.title_contains is None

    def test_roundtrip_through_profile(self, tmp_path):
        profile = Profile(
            name="browser-game",
            client_size=(1920, 1080),
            roi=RelRect(0.1, 0.1, 0.9, 0.9),
            window=WindowSpec(process="chrome.exe", title_contains="моя игра"),
        )
        loaded = Profile.load(profile.save(tmp_path / "p.json"))
        assert loaded.window == profile.window

    def test_profile_without_window_targets_dota(self, tmp_path):
        """Профили, написанные до появления поля, читаться не перестают."""
        path = tmp_path / "p.json"
        path.write_text(
            json.dumps({"name": "p", "client_size": [1920, 1080], "roi_rel": [0.1, 0.1, 0.9, 0.9]}),
            encoding="utf-8",
        )
        assert Profile.load(path).window == DOTA_WINDOW

    def test_unknown_field_is_named(self, tmp_path):
        path = tmp_path / "p.json"
        path.write_text(
            json.dumps(
                {
                    "name": "p",
                    "client_size": [1920, 1080],
                    "roi_rel": [0.1, 0.1, 0.9, 0.9],
                    "window": {"process": "x.exe", "windwo_class": "SDL_app"},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ProfileError, match="windwo_class"):
            Profile.load(path)

    def test_empty_window_object_is_rejected(self, tmp_path):
        path = tmp_path / "p.json"
        path.write_text(
            json.dumps(
                {
                    "name": "p",
                    "client_size": [1920, 1080],
                    "roi_rel": [0.1, 0.1, 0.9, 0.9],
                    "window": {},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ProfileError, match="хотя бы один признак"):
            Profile.load(path)


class TestProfileErrors:
    """FR-CFG-5: ошибка называет файл и поле, а не падает KeyError."""

    def test_missing_file_suggests_calibration(self, tmp_path):
        with pytest.raises(ProfileError, match="calibrate-roi"):
            Profile.load(tmp_path / "нет-такого.json")

    def test_broken_json_names_the_file(self, tmp_path):
        path = tmp_path / "broken.json"
        path.write_text("{ это не json", encoding="utf-8")
        with pytest.raises(ProfileError, match="broken.json"):
            Profile.load(path)

    @pytest.mark.parametrize("field", ["name", "client_size", "roi_rel"])
    def test_missing_field_is_named(self, tmp_path, field):
        data = {
            "name": "p",
            "client_size": [1920, 1080],
            "roi_rel": [0.1, 0.1, 0.9, 0.9],
        }
        del data[field]
        path = tmp_path / "p.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ProfileError, match=field):
            Profile.load(path)

    def test_wrong_type_is_named(self, tmp_path):
        path = tmp_path / "p.json"
        path.write_text(
            json.dumps({"name": 5, "client_size": [1920, 1080], "roi_rel": [0.1, 0.1, 0.9, 0.9]}),
            encoding="utf-8",
        )
        with pytest.raises(ProfileError, match="name"):
            Profile.load(path)

    def test_bool_does_not_pass_as_int(self, tmp_path):
        """bool — подкласс int; True в качестве числа проходить не должен."""
        path = tmp_path / "p.json"
        path.write_text(
            json.dumps(
                {
                    "name": "p",
                    "client_size": [1920, 1080],
                    "roi_rel": [0.1, 0.1, 0.9, 0.9],
                    "latency": {
                        "median_ms": 40.0,
                        "mad_ms": 2.0,
                        "samples": True,
                        "measured_at": "2026-08-09T00:00:00+00:00",
                    },
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ProfileError, match="samples"):
            Profile.load(path)

    def test_degenerate_roi_rejected_on_load(self, tmp_path):
        path = tmp_path / "p.json"
        path.write_text(
            json.dumps({"name": "p", "client_size": [1920, 1080], "roi_rel": [0.9, 0.1, 0.1, 0.9]}),
            encoding="utf-8",
        )
        with pytest.raises(ProfileError, match="roi_rel"):
            Profile.load(path)


class TestLatencyRequirement:
    def test_require_latency_tells_what_to_run(self):
        profile = Profile("lockpick", (1920, 1080), RelRect(0.1, 0.1, 0.9, 0.9))
        with pytest.raises(ProfileError, match="calibrate-latency"):
            profile.require_latency()

    def test_wide_spread_is_not_reliable(self):
        """FR-LAT-5: разброс выше порога — попадание в узкое окно ненадёжно."""
        assert not LatencyModel.now(median_ms=45.0, mad_ms=20.0, samples=20).is_reliable
        assert LatencyModel.now(median_ms=45.0, mad_ms=4.0, samples=20).is_reliable


def test_display_path_is_relative_for_project_files():
    """FR-SEC-2: в сообщениях не должно быть C:\\Users\\<имя>."""
    shown = _display_path(PROJECT_ROOT / "profiles" / "p.json")
    assert shown == os.path.join("profiles", "p.json")
    assert not os.path.isabs(shown)


def test_display_path_falls_back_to_name_outside_project(tmp_path):
    """Файл вне проекта показывается именем — путь наружу не светим."""
    assert _display_path(tmp_path / "secret" / "p.json") == "p.json"
