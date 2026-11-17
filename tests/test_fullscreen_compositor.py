"""Tests for the shared fullscreen compositor adapter."""

import sys
import threading
import time
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _mock_fullscreen_pyobjc(mock_pyobjc):
    sys.modules.pop("spoke.fullscreen_compositor", None)
    yield
    sys.modules.pop("spoke.fullscreen_compositor", None)


class _FakeWindow:
    def __init__(self, window_number):
        self._window_number = window_number

    def windowNumber(self):
        return self._window_number


def _retained_compositor(monkeypatch):
    from unittest.mock import MagicMock
    import spoke.fullscreen_compositor as mod
    import spoke.metal_warp as metal
    import AppKit
    pipeline = MagicMock()
    monkeypatch.setattr(metal, "get_metal_warp_pipeline", lambda: pipeline)
    windows, layers, links, paused, disposed = [], [], [], [], []
    def window(*args):
        value = MagicMock()
        value.windowNumber.return_value = len(windows) + 1000
        windows.append(value)
        return value
    def layer():
        value = MagicMock()
        layers.append(value)
        return value
    monkeypatch.setattr(AppKit.NSWindow.alloc(), "initWithContentRect_styleMask_backing_defer_", window)
    monkeypatch.setattr(mod.objc, "lookUpClass", lambda name: SimpleNamespace(
        alloc=lambda: SimpleNamespace(init=layer)), raising=False)
    def link(callback):
        value = object()
        links.append(value)
        return value
    monkeypatch.setattr(metal, "_create_display_link", link)
    monkeypatch.setattr(metal, "_start_display_link", lambda value: None)
    monkeypatch.setattr(metal, "_pause_display_link", paused.append, raising=False)
    monkeypatch.setattr(metal, "_stop_display_link", disposed.append)
    monkeypatch.setattr(mod.FullScreenCompositor, "_start_capture_async",
                        lambda self, on_capture_state=None: on_capture_state("started", None))
    dimensions = {"width": 1000, "scale": 2}
    screen = SimpleNamespace(
        frame=lambda: SimpleNamespace(origin=SimpleNamespace(x=0, y=0),
            size=SimpleNamespace(width=dimensions["width"], height=800)),
        backingScaleFactor=lambda: dimensions["scale"],
    )
    return mod, screen, dimensions, pipeline, windows, layers, links, paused, disposed


def test_last_client_release_retains_inactive_presentation_and_reacquires_it(monkeypatch):
    mod, screen, _, _, windows, layers, links, paused, disposed = _retained_compositor(monkeypatch)
    registry = mod.OverlayCompositorRegistry()
    host = registry.host_for_screen(screen)
    def publish():
        client = host.register_client(_identity("preview", host.display_id),
                                      window=_FakeWindow(99), content_view=object())
        assert client.publish(_snapshot("preview"))
        return client
    first = publish()
    compositor = host._compositor
    window, layer, display_link = compositor._window, compositor._metal_layer, compositor._display_link
    compositor._latest_iosurface = object()
    compositor._latest_pixel_buffer = object()
    first.release()
    assert compositor._window is window, "last release destroyed the reusable window"
    assert compositor._metal_layer is layer
    assert compositor._display_link is display_link
    assert not compositor._running
    assert compositor._latest_iosurface is compositor._latest_pixel_buffer is None
    window.orderOut_.assert_called()
    assert paused == [display_link] and disposed == []
    assert registry.host_for_screen(screen) is host
    second = publish()
    assert len(windows) == len(layers) == len(links) == 1
    second.release()
    registry.release_empty_hosts()
    assert compositor._window is compositor._metal_layer is compositor._display_link is None
    assert disposed == [display_link]


@pytest.mark.parametrize("change", ["width", "scale"])
def test_retained_presentation_rebuilds_on_display_geometry_change(monkeypatch, change):
    mod, screen, dimensions, _, windows, layers, links, _, _ = _retained_compositor(monkeypatch)
    host = mod.OverlayCompositorRegistry().host_for_screen(screen)
    client = host.register_client(_identity("preview", host.display_id),
                                  window=_FakeWindow(99), content_view=object())
    assert client.publish(_snapshot("preview"))
    client.release()
    dimensions[change] += 1
    again = host.register_client(_identity("preview", host.display_id),
                                 window=_FakeWindow(99), content_view=object())
    assert again.publish(_snapshot("preview"))
    assert len(windows) == len(layers) == len(links) == 2


def test_retained_capture_rejects_previous_session_surface(monkeypatch):
    from spoke.fullscreen_compositor import FullScreenCompositor, _CaptureStartAttempt
    from spoke import metal_warp
    monkeypatch.setattr(metal_warp, "get_metal_warp_pipeline", lambda: object())
    compositor = FullScreenCompositor(object())
    previous = _CaptureStartAttempt(generation=1, on_state=None)
    current = _CaptureStartAttempt(generation=2, on_state=None)
    current.state = "started"
    compositor._capture_attempt = current
    compositor._running = True
    compositor.submit_iosurface("fresh", width=8, height=8, capture_attempt=current)
    compositor.submit_iosurface("stale", width=8, height=8, capture_attempt=previous)
    assert compositor._latest_iosurface == "fresh"


def test_warm_window_waits_for_current_gpu_completion_without_old_reveal(monkeypatch):
    from PyObjCTools import AppHelper
    mod, screen, _, pipeline, _, _, _, _, _ = _retained_compositor(monkeypatch)
    queued, completed = [], []
    monkeypatch.setattr(AppHelper, "callAfter", lambda fn, *args: queued.append((fn, args)))
    def render(*args, **kwargs):
        if kwargs.get("on_completed"):
            completed.append(kwargs["on_completed"])
        return True
    pipeline.warp_to_drawable.side_effect = render
    host = mod.OverlayCompositorRegistry().host_for_screen(screen)
    def publish():
        client = host.register_client(_identity("preview", host.display_id),
                                      window=_FakeWindow(99), content_view=object())
        assert client.publish(_snapshot("preview"))
        return client
    publish().release()
    second = publish()
    compositor = host._compositor
    window = compositor._window
    assert window.setAlphaValue_.call_args.args == (0.0,)
    compositor.submit_iosurface("fresh", width=1000, height=800)
    compositor._on_display_link()
    assert len(completed) == 1, "warm frame did not request asynchronous GPU completion"
    completed.pop()(True)
    second.release()
    publish()
    for fn, args in queued:
        fn(*args)
    assert window.setAlphaValue_.call_args.args == (0.0,), "old completion revealed a newer session"
    queued.clear()
    compositor.submit_iosurface("fresh-again", width=1000, height=800)
    compositor._on_display_link()
    completed.pop()(True)
    for fn, args in queued:
        fn(*args)
    assert window.setAlphaValue_.call_args.args == (1.0,)


def test_retained_host_reopens_house_without_replaying_old_cancellation(monkeypatch):
    import importlib.util
    from pathlib import Path
    # Keep this mocked consumer class out of later native UI imports.
    spec = importlib.util.spec_from_file_location(
        "spoke._house_reuse_contract", Path(__file__).parents[1] / "spoke/house_window.py")
    house = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(house)
    mod, screen, _, _, _, _, _, _, _ = _retained_compositor(monkeypatch)
    registry = mod.OverlayCompositorRegistry()
    host = registry.host_for_screen(screen)
    first = host.register_client(_identity("popup", host.display_id),
                                 window=_FakeWindow(99), content_view=object())
    assert first.publish(_snapshot("popup"))
    first.release()
    host = registry.host_for_screen(screen)
    shell = house.HouseWindowShell.alloc().init()
    shell.visible = True
    shell._panel = None
    shell._shell_host = host
    shell._shell_client_id = "popup"
    shell._shell_registered = True
    shell._shell_sidecars_registered = False
    statuses, delivered = [], []
    shell._shell_status = statuses.append
    client = host.register_client(_identity("popup", host.display_id),
        window=_FakeWindow(99), content_view=object(),
        on_capture_state=lambda state, error: delivered.append({
            "host": host, "state": state, "error": error}))
    assert client.publish(_snapshot("popup"))
    for payload in delivered:
        shell.opticalShellCaptureStateChanged_(payload)
    assert [payload["state"] for payload in delivered] == ["started"]
    assert host.client_count == 1 and host._compositor._running
    assert shell._shell_host is host and shell._shell_registered
    assert "Native presentation; optical shell stopped" not in statuses


def test_failed_warm_completion_retries_same_frame_then_reveals(monkeypatch):
    from PyObjCTools import AppHelper
    mod, screen, _, pipeline, _, _, _, _, _ = _retained_compositor(monkeypatch)
    queued, completed = [], []
    monkeypatch.setattr(AppHelper, "callAfter", lambda fn, *args: queued.append((fn, args)))
    def render(*args, **kwargs):
        completed.append(kwargs["on_completed"])
        return True
    pipeline.warp_to_drawable.side_effect = render
    host = mod.OverlayCompositorRegistry().host_for_screen(screen)
    def publish():
        client = host.register_client(_identity("preview", host.display_id),
                                      window=_FakeWindow(99), content_view=object())
        assert client.publish(_snapshot("preview"))
        return client
    publish().release()
    publish()
    compositor = host._compositor
    compositor.submit_iosurface("one-current-capture", width=1000, height=800)
    compositor._on_display_link()
    compositor._on_display_link()
    assert pipeline.warp_to_drawable.call_count == 1
    completed.pop()(False)
    for fn, args in queued:
        fn(*args)
    queued.clear()
    compositor._on_display_link()
    assert pipeline.warp_to_drawable.call_count == 2, "failed warm frame was suppressed as duplicate"
    completed.pop()(True)
    for fn, args in queued:
        fn(*args)
    assert compositor._window.setAlphaValue_.call_args.args == (1.0,)
    assert not compositor._awaiting_resume_frame
    compositor._on_display_link()
    assert pipeline.warp_to_drawable.call_count == 2


def test_compositor_layer_matches_the_captured_display_color_space(monkeypatch):
    import importlib
    from unittest.mock import MagicMock
    module = importlib.import_module("spoke.fullscreen_compositor")
    color_space = object()
    layer = MagicMock()
    monkeypatch.setattr(module.objc, "lookUpClass", lambda name: SimpleNamespace(
        alloc=lambda: SimpleNamespace(init=lambda: layer)), raising=False)
    compositor = module.FullScreenCompositor.__new__(module.FullScreenCompositor)
    compositor._screen = SimpleNamespace(
        frame=lambda: SimpleNamespace(origin=SimpleNamespace(x=0, y=0),
                                      size=SimpleNamespace(width=1000, height=800)),
        backingScaleFactor=lambda: 2,
        colorSpace=lambda: SimpleNamespace(CGColorSpace=lambda: color_space),
    )
    compositor._pipeline = SimpleNamespace(device=object())
    compositor._create_fullscreen_window()
    layer.setColorspace_.assert_called_once_with(color_space)


def test_fixed_capture_viewport_maps_display_pixels_without_scaling_lens(monkeypatch):
    import importlib
    module = importlib.import_module("spoke.fullscreen_compositor")
    metal_warp = importlib.import_module("spoke.metal_warp")

    monkeypatch.setattr(metal_warp, "get_metal_warp_pipeline", lambda: object())
    screen = SimpleNamespace(
        frame=lambda: SimpleNamespace(
            origin=SimpleNamespace(x=-1000, y=200),
            size=SimpleNamespace(width=1000, height=800)),
        backingScaleFactor=lambda: 2.0,
    )
    compositor = module.FullScreenCompositor(screen, capture_rect=(100, 50, 400, 300))
    viewport = compositor._capture_viewport
    assert viewport.pixel_size == (800, 600)
    assert viewport.window_rect == ((-900, 650), (400, 300))
    original = {"center_x": 600, "center_y": 400, "content_width_points": 200,
                "content_height_points": 80, "client_id": "test"}
    assert viewport.local_config(original) == {**original, "center_x": 400, "center_y": 300}
    assert original["center_x"] == 600


@pytest.mark.parametrize("rect", [(-1, 0, 10, 10), (0, 0, 1001, 10),
                                    (0, 0, 10, 0), (0.1, 0, 10, 10),
                                    (float("nan"), 0, 10, 10)])
def test_fixed_capture_viewport_rejects_clipped_or_fractional_pixel_routes(monkeypatch, rect):
    import importlib
    module = importlib.import_module("spoke.fullscreen_compositor")
    metal_warp = importlib.import_module("spoke.metal_warp")

    monkeypatch.setattr(metal_warp, "get_metal_warp_pipeline", lambda: object())
    screen = SimpleNamespace(
        frame=lambda: SimpleNamespace(
            origin=SimpleNamespace(x=0, y=0), size=SimpleNamespace(width=1000, height=800)),
        backingScaleFactor=lambda: 2.0,
    )
    with pytest.raises(ValueError, match="capture viewport"):
        module.FullScreenCompositor(screen, capture_rect=rect)


class _FakeCompositorWindow:
    def __init__(self):
        self.alphas = []
        self.order_front_calls = 0

    def setAlphaValue_(self, alpha):
        self.alphas.append(float(alpha))

    def orderFrontRegardless(self):
        self.order_front_calls += 1


class _FakeFullScreenCompositor:
    instances = []

    def __init__(self, screen):
        self.screen = screen
        self.started_configs = []
        self.updated_configs = []
        self.excluded_window_ids = []
        self.stop_calls = 0
        self.sampled_configs = []
        self.sampled_brightness = 0.55
        self.presented_count = 0
        self.diagnostics = {
            "capture_fps": 30.0,
            "display_link_ticks": 7,
            "presented_frames": 5,
            "duplicate_frames": 1,
            "skipped_frames": 2,
            "brightness_samples": 3,
            "avg_warp_to_drawable_ms": 0.4,
        }
        _FakeFullScreenCompositor.instances.append(self)

    def start(self, shell_config, *, on_capture_state=None):
        self.started_configs.append(dict(shell_config))
        if on_capture_state is not None:
            on_capture_state("pending", None)
            on_capture_state("started", None)
        return True

    def update_shell_configs(self, shell_configs):
        self.updated_configs.append([dict(config) for config in shell_configs])

    def set_excluded_window_ids(self, window_ids):
        self.excluded_window_ids = list(window_ids)

    def sample_brightness_for_config(self, shell_config):
        self.sampled_configs.append(dict(shell_config))
        return float(shell_config["initial_brightness"])

    def refresh_brightness(self):
        return None

    def stop(self):
        self.stop_calls += 1

    def suspend(self):
        self.stop()

    def diagnostics_snapshot(self):
        return dict(self.diagnostics)


class _ResidentFakeFullScreenCompositor(_FakeFullScreenCompositor):
    def __init__(self, screen):
        super().__init__(screen)
        self._presented_count = 5
        self._config_generation = 0
        self._rendered_config_generation = 0
        self.config_present_callbacks = []

    def update_shell_configs(self, shell_configs):
        super().update_shell_configs(shell_configs)
        self._config_generation += 1

    def set_on_config_present(self, callback, *, min_config_generation=None):
        self.config_present_callbacks.append((min_config_generation, callback))


def _reset_fake_compositor(monkeypatch):
    import spoke.fullscreen_compositor as fullscreen_compositor

    _FakeFullScreenCompositor.instances.clear()
    fullscreen_compositor._shared_overlay_hosts.clear()
    monkeypatch.setattr(
        fullscreen_compositor,
        "FullScreenCompositor",
        _FakeFullScreenCompositor,
    )
    return fullscreen_compositor


def _identity(client_id, display_id="display-1", role="assistant"):
    from spoke.fullscreen_compositor import OverlayClientIdentity

    return OverlayClientIdentity(client_id=client_id, display_id=display_id, role=role)


def _snapshot(
    client_id,
    generation=1,
    *,
    role="assistant",
    brightness=0.25,
    z_index=0,
    optical_field=None,
):
    from spoke.fullscreen_compositor import (
        OpticalShellGeometrySnapshot,
        OpticalShellMaterialSnapshot,
        OverlayRenderSnapshot,
    )

    return OverlayRenderSnapshot(
        identity=_identity(client_id, role=role),
        generation=generation,
        visible=True,
        geometry=OpticalShellGeometrySnapshot(
            center_x=10.0 + generation,
            center_y=20.0,
            content_width_points=300.0,
            content_height_points=80.0,
            corner_radius_points=16.0,
            cut_radius_points=16.0,
            band_width_points=8.0,
            tail_width_points=12.0,
        ),
        material=OpticalShellMaterialSnapshot(initial_brightness=brightness),
        z_index=z_index,
        optical_field=optical_field,
    )


def test_overlay_render_snapshot_is_immutable(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    registry = fullscreen_compositor.OverlayCompositorRegistry()
    screen = object()
    host = registry.host_for_screen(screen)
    client = host.register_client(
        _identity("assistant.command"),
        window=_FakeWindow(101),
        content_view=object(),
    )
    snapshot = _snapshot("assistant.command", brightness=0.41)

    with pytest.raises(FrozenInstanceError):
        snapshot.geometry.center_x = 99.0
    with pytest.raises(FrozenInstanceError):
        snapshot.material.initial_brightness = 0.99

    assert client.publish(snapshot)
    legacy_config = {"center_x": 1.0, "initial_brightness": 0.2}
    client.update_shell_config(legacy_config)
    legacy_config["center_x"] = 999.0

    rendered = host.render_snapshots()[0]
    assert rendered.geometry.center_x == pytest.approx(1.0)


def test_snapshot_round_trip_preserves_preview_warp_shape_controls():
    from spoke.fullscreen_compositor import (
        _snapshot_from_shell_config,
        _snapshot_to_shell_config,
    )

    identity = _identity("preview.transcription", role="preview")
    snapshot = _snapshot_from_shell_config(
        identity,
        {
            "center_x": 123.0,
            "center_y": 456.0,
            "content_width_points": 600.0,
            "content_height_points": 80.0,
            "corner_radius_points": 16.0,
            "cut_radius_points": 18.0,
            "band_width_points": 11.3,
            "tail_width_points": 8.5,
            "initial_brightness": 0.37,
            "bleed_zone_frac": 0.8,
            "exterior_mix_width_points": 20.0,
            "x_squeeze": 2.5,
            "y_squeeze": 1.5,
        },
        generation=7,
    )

    assert snapshot.geometry.cut_radius_points == pytest.approx(18.0)
    assert snapshot.material.bleed_zone_frac == pytest.approx(0.8)
    assert snapshot.material.exterior_mix_width_points == pytest.approx(20.0)
    assert snapshot.material.x_squeeze == pytest.approx(2.5)
    assert snapshot.material.y_squeeze == pytest.approx(1.5)

    round_trip = _snapshot_to_shell_config(snapshot)
    assert round_trip["cut_radius_points"] == pytest.approx(18.0)
    assert round_trip["bleed_zone_frac"] == pytest.approx(0.8)
    assert round_trip["exterior_mix_width_points"] == pytest.approx(20.0)
    assert round_trip["x_squeeze"] == pytest.approx(2.5)
    assert round_trip["y_squeeze"] == pytest.approx(1.5)


def test_snapshot_round_trip_preserves_shell_mip_blur_strength():
    from spoke.fullscreen_compositor import (
        _snapshot_from_shell_config,
        _snapshot_to_shell_config,
    )

    identity = _identity("assistant.command", role="assistant")
    snapshot = _snapshot_from_shell_config(
        identity,
        {
            "center_x": 123.0,
            "center_y": 456.0,
            "content_width_points": 600.0,
            "content_height_points": 80.0,
            "corner_radius_points": 16.0,
            "band_width_points": 11.3,
            "tail_width_points": 8.5,
            "initial_brightness": 0.37,
            "mip_blur_strength": 0.0,
        },
        generation=7,
    )

    assert snapshot.material.mip_blur_strength == pytest.approx(0.0)
    round_trip = _snapshot_to_shell_config(snapshot)
    assert round_trip["mip_blur_strength"] == pytest.approx(0.0)


def test_snapshot_round_trip_preserves_presentation_ledger_fields():
    from spoke.fullscreen_compositor import (
        _snapshot_from_shell_config,
        _snapshot_to_shell_config,
    )

    identity = _identity("assistant.command", role="assistant")
    snapshot = _snapshot_from_shell_config(
        identity,
        {
            "center_x": 123.0,
            "center_y": 456.0,
            "content_width_points": 600.0,
            "content_height_points": 80.0,
            "corner_radius_points": 16.0,
            "band_width_points": 11.3,
            "tail_width_points": 8.5,
            "initial_brightness": 0.37,
            "presentation_generation": 13,
            "presentation_requested_state": "opening",
            "presentation_publisher_state": "compositor_configured",
        },
        generation=7,
    )

    round_trip = _snapshot_to_shell_config(snapshot)

    assert round_trip["presentation_generation"] == 13
    assert round_trip["presentation_requested_state"] == "opening"
    assert round_trip["presentation_publisher_state"] == "compositor_configured"


def test_snapshot_round_trip_preserves_gpu_shell_material_controls():
    from spoke.fullscreen_compositor import (
        _snapshot_from_shell_config,
        _snapshot_to_shell_config,
    )

    identity = _identity("assistant.command", role="assistant")
    snapshot = _snapshot_from_shell_config(
        identity,
        {
            "center_x": 123.0,
            "center_y": 456.0,
            "content_width_points": 600.0,
            "content_height_points": 80.0,
            "corner_radius_points": 16.0,
            "band_width_points": 11.3,
            "tail_width_points": 8.5,
            "initial_brightness": 0.37,
            "gpu_material_enabled": 1.0,
            "gpu_material_brightness": 0.62,
            "gpu_material_opacity": 0.81,
            "gpu_material_feather_points": 140.0,
            "gpu_material_fill_overscan_points": 5.2,
            "gpu_material_base_width_points": 600.0,
            "gpu_material_base_height_points": 80.0,
            "gpu_material_base_corner_radius_points": 16.0,
            "gpu_material_height_frac": 0.33,
            "gpu_material_text_contrast_bias": 0.64,
            "gpu_material_ridge_emphasis": 0.35,
        },
        generation=7,
    )

    assert snapshot.material.gpu_material_enabled == pytest.approx(1.0)
    assert snapshot.material.gpu_material_brightness == pytest.approx(0.62)
    assert snapshot.material.gpu_material_opacity == pytest.approx(0.81)
    assert snapshot.material.gpu_material_feather_points == pytest.approx(140.0)
    assert snapshot.material.gpu_material_fill_overscan_points == pytest.approx(5.2)
    assert snapshot.material.gpu_material_base_width_points == pytest.approx(600.0)
    assert snapshot.material.gpu_material_base_height_points == pytest.approx(80.0)
    assert snapshot.material.gpu_material_base_corner_radius_points == pytest.approx(16.0)
    assert snapshot.material.gpu_material_height_frac == pytest.approx(0.33)
    assert snapshot.material.gpu_material_text_contrast_bias == pytest.approx(0.64)
    assert snapshot.material.gpu_material_ridge_emphasis == pytest.approx(0.35)

    round_trip = _snapshot_to_shell_config(snapshot)
    assert round_trip["gpu_material_enabled"] == pytest.approx(1.0)
    assert round_trip["gpu_material_brightness"] == pytest.approx(0.62)
    assert round_trip["gpu_material_opacity"] == pytest.approx(0.81)
    assert round_trip["gpu_material_feather_points"] == pytest.approx(140.0)
    assert round_trip["gpu_material_fill_overscan_points"] == pytest.approx(5.2)
    assert round_trip["gpu_material_base_width_points"] == pytest.approx(600.0)
    assert round_trip["gpu_material_base_height_points"] == pytest.approx(80.0)
    assert round_trip["gpu_material_base_corner_radius_points"] == pytest.approx(16.0)
    assert round_trip["gpu_material_height_frac"] == pytest.approx(0.33)
    assert round_trip["gpu_material_text_contrast_bias"] == pytest.approx(0.64)
    assert round_trip["gpu_material_ridge_emphasis"] == pytest.approx(0.35)


def test_snapshot_round_trip_preserves_presentation_arbitration_fields():
    from spoke.fullscreen_compositor import (
        _snapshot_from_shell_config,
        _snapshot_to_shell_config,
    )

    identity = _identity("preview.transcription", role="preview")
    snapshot = _snapshot_from_shell_config(
        identity,
        {
            "center_x": 123.0,
            "center_y": 456.0,
            "content_width_points": 600.0,
            "content_height_points": 80.0,
            "corner_radius_points": 16.0,
            "band_width_points": 11.3,
            "tail_width_points": 8.5,
            "initial_brightness": 0.37,
            "presentation_layer": "user_preview",
            "presentation_order": 40,
            "visibility_scope": "independent",
        },
        generation=7,
    )

    assert snapshot.presentation_layer == "user_preview"
    assert snapshot.presentation_order == 40
    assert snapshot.visibility_scope == "independent"
    round_trip = _snapshot_to_shell_config(snapshot)
    assert round_trip["presentation_layer"] == "user_preview"
    assert round_trip["presentation_order"] == 40
    assert round_trip["visibility_scope"] == "independent"


def test_snapshot_round_trip_preserves_scar_warp_controls():
    from spoke.fullscreen_compositor import (
        _snapshot_from_shell_config,
        _snapshot_to_shell_config,
    )

    identity = _identity("assistant.command", role="assistant")
    snapshot = _snapshot_from_shell_config(
        identity,
        {
            "center_x": 123.0,
            "center_y": 456.0,
            "content_width_points": 600.0,
            "content_height_points": 80.0,
            "corner_radius_points": 16.0,
            "band_width_points": 11.3,
            "tail_width_points": 8.5,
            "initial_brightness": 0.37,
            "warp_mode": 1.0,
            "scar_amount": -0.25,
            "scar_seam_length_frac": 0.61,
            "scar_seam_thickness_frac": 0.42,
            "scar_seam_focus_frac": 0.23,
            "scar_vertical_grip": 0.52,
            "scar_horizontal_grip": 0.18,
            "scar_axis_rotation": 1.0,
            "scar_mirrored_lip": 1.0,
        },
        generation=7,
    )

    assert snapshot.material.warp_mode == pytest.approx(1.0)
    assert snapshot.material.scar_amount == pytest.approx(-0.25)
    assert snapshot.material.scar_seam_length_frac == pytest.approx(0.61)
    assert snapshot.material.scar_seam_thickness_frac == pytest.approx(0.42)
    assert snapshot.material.scar_seam_focus_frac == pytest.approx(0.23)
    assert snapshot.material.scar_vertical_grip == pytest.approx(0.52)
    assert snapshot.material.scar_horizontal_grip == pytest.approx(0.18)
    assert snapshot.material.scar_axis_rotation == pytest.approx(1.0)
    assert snapshot.material.scar_mirrored_lip == pytest.approx(1.0)
    round_trip = _snapshot_to_shell_config(snapshot)
    assert round_trip["warp_mode"] == pytest.approx(1.0)
    assert round_trip["scar_amount"] == pytest.approx(-0.25)
    assert round_trip["scar_seam_length_frac"] == pytest.approx(0.61)
    assert round_trip["scar_seam_thickness_frac"] == pytest.approx(0.42)
    assert round_trip["scar_seam_focus_frac"] == pytest.approx(0.23)
    assert round_trip["scar_vertical_grip"] == pytest.approx(0.52)
    assert round_trip["scar_horizontal_grip"] == pytest.approx(0.18)
    assert round_trip["scar_axis_rotation"] == pytest.approx(1.0)
    assert round_trip["scar_mirrored_lip"] == pytest.approx(1.0)


def test_registry_reuses_one_host_per_display_for_distinct_clients(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    registry = fullscreen_compositor.OverlayCompositorRegistry()
    screen = object()
    host = registry.host_for_screen(screen)
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(201),
        content_view=object(),
    )
    preview = registry.host_for_screen(screen).register_client(
        _identity("preview.transcription", host.display_id, "preview"),
        window=_FakeWindow(202),
        content_view=object(),
    )

    assert registry.host_for_screen(screen) is host
    assert len(_FakeFullScreenCompositor.instances) == 1
    assert assistant.publish(_snapshot("assistant.command", z_index=10))
    assert preview.publish(_snapshot("preview.transcription", role="preview", z_index=5))

    assert [s.identity.client_id for s in host.render_snapshots()] == [
        "preview.transcription",
        "assistant.command",
    ]
    assert [config["client_id"] for config in _FakeFullScreenCompositor.instances[0].updated_configs[-1]] == [
        "preview.transcription",
        "assistant.command",
    ]


def test_host_arbitrates_sibling_surfaces_by_presentation_order_then_z_index(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(211),
        content_view=object(),
    )
    preview = host.register_client(
        _identity("preview.transcription", host.display_id, "preview"),
        window=_FakeWindow(212),
        content_view=object(),
    )
    card = host.register_client(
        _identity("agent.card.codex-1", host.display_id, "assistant"),
        window=_FakeWindow(213),
        content_view=object(),
    )

    assert assistant.update_shell_config(
        {
            "center_x": 10.0,
            "presentation_layer": "assistant_shell",
            "presentation_order": 20,
            "z_index": 99,
        }
    )
    assert preview.update_shell_config(
        {
            "center_x": 20.0,
            "presentation_layer": "user_preview",
            "presentation_order": 40,
            "z_index": 0,
        }
    )
    assert card.update_shell_config(
        {
            "center_x": 30.0,
            "presentation_layer": "agent_card",
            "presentation_order": 20,
            "z_index": 5,
        }
    )

    assert [snapshot.identity.client_id for snapshot in host.render_snapshots()] == [
        "agent.card.codex-1",
        "assistant.command",
        "preview.transcription",
    ]
    compositor_configs = _FakeFullScreenCompositor.instances[0].updated_configs[-1]
    assert [config["client_id"] for config in compositor_configs] == [
        "agent.card.codex-1",
        "assistant.command",
        "preview.transcription",
    ]


def test_legacy_add_client_preserves_non_assistant_role_from_shell_config(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())

    assert host.add_client(
        "perceptasia.throughglass",
        _FakeWindow(221),
        object(),
        {
            "role": "hud",
            "center_x": 30.0,
            "presentation_layer": "hud",
            "presentation_order": 42,
        },
    )

    snapshot = host.render_snapshots()[0]
    assert snapshot.identity.client_id == "perceptasia.throughglass"
    assert snapshot.identity.role == "hud"


def test_assistant_visibility_update_does_not_hide_visible_sibling_client(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(231),
        content_view=object(),
    )
    throughglass = host.register_client(
        _identity("perceptasia.throughglass", host.display_id, "hud"),
        window=_FakeWindow(232),
        content_view=object(),
    )

    assert assistant.update_shell_config({"center_x": 10.0, "visible": True})
    assert throughglass.update_shell_config({"center_x": 20.0, "visible": True})
    compositor = _FakeFullScreenCompositor.instances[0]
    compositor._window = _FakeCompositorWindow()
    compositor.updated_configs.clear()

    assert host.set_client_visibility("assistant.command", False)

    latest = compositor.updated_configs[-1]
    assert [config["client_id"] for config in latest] == ["perceptasia.throughglass"]
    assert latest[0]["visible"] is True
    assert compositor._window.alphas[-1] == pytest.approx(1.0)


def test_client_visibility_noop_does_not_republish_sibling_configs(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(241),
        content_view=object(),
    )
    throughglass = host.register_client(
        _identity("perceptasia.throughglass", host.display_id, "hud"),
        window=_FakeWindow(242),
        content_view=object(),
    )

    assert assistant.update_shell_config({"center_x": 10.0, "visible": True})
    assert throughglass.update_shell_config({"center_x": 20.0, "visible": True})
    compositor = _FakeFullScreenCompositor.instances[0]
    compositor._window = _FakeCompositorWindow()
    compositor.updated_configs.clear()

    assert host.set_client_visibility("assistant.command", True)

    assert compositor.updated_configs == []
    assert compositor._window.alphas[-1] == pytest.approx(1.0)


def test_assistant_visibility_preserves_throughglass_sibling_shell(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(251),
        content_view=object(),
    )
    throughglass = host.register_client(
        _identity("perceptasia.throughglass", host.display_id, "hud"),
        window=_FakeWindow(252),
        content_view=object(),
    )

    assert throughglass.update_shell_config(
        {
            "center_x": 20.0,
            "visible": True,
            "presentation_layer": "hud",
            "presentation_order": 42,
        }
    )
    assert assistant.update_shell_config({"center_x": 10.0, "visible": True})
    compositor = _FakeFullScreenCompositor.instances[0]

    latest = compositor.updated_configs[-1]
    assert [config["client_id"] for config in latest] == [
        "assistant.command",
        "perceptasia.throughglass",
    ]

    assert host.set_client_visibility("assistant.command", False)

    latest = compositor.updated_configs[-1]
    assert [config["client_id"] for config in latest] == ["perceptasia.throughglass"]
    assert latest[0]["visible"] is True


def test_captured_content_client_window_is_not_excluded_from_compositor_capture(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(261),
        content_view=object(),
    )
    throughglass = host.register_client(
        _identity("perceptasia.throughglass", host.display_id, "hud"),
        window=_FakeWindow(262),
        content_view=object(),
    )

    assert assistant.update_shell_config({"center_x": 10.0, "visible": False})
    assert throughglass.update_shell_config(
        {
            "center_x": 20.0,
            "visible": True,
            "presentation_layer": "hud",
            "presentation_order": 42,
            "include_carrier_window_in_capture": True,
        }
    )

    compositor = _FakeFullScreenCompositor.instances[0]
    assert 261 in compositor.excluded_window_ids
    assert 262 not in compositor.excluded_window_ids
    latest = compositor.updated_configs[-1]
    assert latest[0]["include_carrier_window_in_capture"] is True
    assert latest[0]["client_id"] == "perceptasia.throughglass"


def test_captured_content_round_trip_preserves_source_plate_suppression(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    throughglass = host.register_client(
        _identity("perceptasia.throughglass", host.display_id, "hud"),
        window=_FakeWindow(272),
        content_view=object(),
    )

    assert throughglass.update_shell_config(
        {
            "center_x": 20.0,
            "visible": True,
            "presentation_layer": "hud",
            "presentation_order": 42,
            "include_carrier_window_in_capture": True,
            "clip_captured_carrier_to_shell": True,
        }
    )

    compositor = _FakeFullScreenCompositor.instances[0]
    latest = compositor.updated_configs[-1][0]
    assert latest["include_carrier_window_in_capture"] is True
    assert latest["clip_captured_carrier_to_shell"] is True


def test_snapshot_exclusion_ids_survive_sibling_preview_updates(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    throughglass = host.register_client(
        _identity("perceptasia.throughglass", host.display_id, "hud"),
        window=_FakeWindow(281),
        content_view=object(),
    )
    preview = host.register_client(
        _identity("preview.transcription", host.display_id, "preview"),
        window=_FakeWindow(282),
        content_view=object(),
    )

    assert throughglass.update_shell_config(
        {
            "center_x": 20.0,
            "visible": True,
            "presentation_layer": "hud",
            "presentation_order": 42,
            "include_carrier_window_in_capture": False,
        }
    )
    preview_snapshot = _snapshot(
        "preview.transcription",
        role="preview",
        z_index=5,
    )
    preview_snapshot = fullscreen_compositor.OverlayRenderSnapshot(
        identity=preview_snapshot.identity,
        generation=preview_snapshot.generation,
        visible=preview_snapshot.visible,
        geometry=preview_snapshot.geometry,
        material=preview_snapshot.material,
        excluded_window_ids=(90210,),
        z_index=preview_snapshot.z_index,
        optical_field=preview_snapshot.optical_field,
    )
    assert preview.publish(preview_snapshot)

    assert throughglass.update_shell_config(
        {
            "center_x": 21.0,
            "visible": True,
            "presentation_layer": "hud",
            "presentation_order": 42,
            "include_carrier_window_in_capture": False,
        }
    )

    compositor = _FakeFullScreenCompositor.instances[0]
    assert 281 in compositor.excluded_window_ids
    assert 282 in compositor.excluded_window_ids
    assert 90210 in compositor.excluded_window_ids
    assert [config["client_id"] for config in compositor.updated_configs[-1]] == [
        "preview.transcription",
        "perceptasia.throughglass",
    ]


def test_host_batches_multi_client_updates_into_one_publish(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    registry = fullscreen_compositor.OverlayCompositorRegistry()
    host = registry.host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(201),
        content_view=object(),
    )
    seam = host.register_client(
        _identity("assistant.command.dismiss_seam", host.display_id, "assistant"),
        window=_FakeWindow(201),
        content_view=object(),
    )
    assistant.update_shell_config(
        {"center_x": 100.0, "center_y": 200.0, "content_width_points": 300.0}
    )
    compositor = _FakeFullScreenCompositor.instances[0]
    compositor.updated_configs.clear()

    assert host.update_client_configs(
        {
            "assistant.command": {
                "center_x": 101.0,
                "center_y": 200.0,
                "content_width_points": 300.0,
            },
            "assistant.command.dismiss_seam": {
                "center_x": 101.0,
                "center_y": 200.0,
                "content_width_points": 300.0,
                "z_index": 10,
                "warp_mode": 1.0,
            },
        }
    )

    assert seam is not assistant
    assert len(compositor.updated_configs) == 1
    assert [config["client_id"] for config in compositor.updated_configs[0]] == [
        "assistant.command",
        "assistant.command.dismiss_seam",
    ]
    assert compositor.updated_configs[0][0]["center_x"] == pytest.approx(101.0)
    assert compositor.updated_configs[0][1]["warp_mode"] == pytest.approx(1.0)


def test_release_one_client_keeps_host_running_until_last_client_releases(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    registry = fullscreen_compositor.OverlayCompositorRegistry()
    screen = object()
    host = registry.host_for_screen(screen)
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(301),
        content_view=object(),
    )
    preview = host.register_client(
        _identity("preview.transcription", host.display_id, "preview"),
        window=_FakeWindow(302),
        content_view=object(),
    )
    assistant.publish(_snapshot("assistant.command"))
    preview.publish(_snapshot("preview.transcription", role="preview"))
    compositor = _FakeFullScreenCompositor.instances[0]

    assistant.release()

    assert compositor.stop_calls == 0
    assert [s.identity.client_id for s in host.render_snapshots()] == ["preview.transcription"]
    assert registry.host_for_screen(screen) is host

    preview.release()

    assert compositor.stop_calls == 1
    assert registry.host_for_screen(screen) is host


def test_host_stops_when_all_clients_are_hidden(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    registry = fullscreen_compositor.OverlayCompositorRegistry()
    host = registry.host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(351),
        content_view=object(),
    )
    assert assistant.update_shell_config(
        {
            "center_x": 100.0,
            "center_y": 200.0,
            "content_width_points": 300.0,
            "content_height_points": 80.0,
            "visible": True,
        }
    )
    compositor = _FakeFullScreenCompositor.instances[0]

    assert assistant.update_shell_config(
        {
            "center_x": 100.0,
            "center_y": 200.0,
            "content_width_points": 300.0,
            "content_height_points": 80.0,
            "visible": False,
        }
    )

    assert compositor.stop_calls == 1
    assert compositor.updated_configs[-1] == []
    assert host._started is False


def test_brightness_sampling_uses_requesting_client_snapshot(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(401),
        content_view=object(),
    )
    preview = host.register_client(
        _identity("preview.transcription", host.display_id, "preview"),
        window=_FakeWindow(402),
        content_view=object(),
    )
    assistant.publish(_snapshot("assistant.command", brightness=0.17))
    preview.publish(_snapshot("preview.transcription", role="preview", brightness=0.83))

    assert preview.sample_brightness() == pytest.approx(0.83)
    assert _FakeFullScreenCompositor.instances[0].sampled_configs[-1]["client_id"] == "preview.transcription"


def test_refresh_brightness_uses_requesting_client_snapshot(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(405),
        content_view=object(),
    )
    preview = host.register_client(
        _identity("preview.transcription", host.display_id, "preview"),
        window=_FakeWindow(406),
        content_view=object(),
    )
    assistant.publish(_snapshot("assistant.command", brightness=0.17))
    preview.publish(_snapshot("preview.transcription", role="preview", brightness=0.83))

    preview.refresh_brightness()

    compositor = _FakeFullScreenCompositor.instances[0]
    assert compositor.sampled_configs
    assert compositor.sampled_configs[-1]["client_id"] == "preview.transcription"


def test_fullscreen_compositor_brightness_uses_latest_pixel_buffer_not_windowserver(monkeypatch):
    import Quartz
    import spoke.fullscreen_compositor as fullscreen_compositor

    from spoke.fullscreen_compositor import FullScreenCompositor

    pixel_buffer = object()
    pixel_calls = []
    windowserver_calls = []

    def sample_pixel_buffer(pb, width, height, config, screen):
        pixel_calls.append((pb, width, height, dict(config), screen))
        return 0.82

    monkeypatch.setattr(
        fullscreen_compositor,
        "_sample_pixel_buffer_brightness",
        sample_pixel_buffer,
        raising=False,
    )
    monkeypatch.setattr(
        Quartz,
        "CGWindowListCreateImage",
        lambda *args: windowserver_calls.append(args) or None,
        raising=False,
    )

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._lock = threading.Lock()
    compositor._screen = object()
    compositor._window = None
    compositor._latest_iosurface = object()
    compositor._latest_pixel_buffer = pixel_buffer
    compositor._latest_width = 120
    compositor._latest_height = 80
    compositor._sampled_brightness = 0.5
    compositor._presented_count = 0

    brightness = compositor.sample_brightness_for_config(
        {
            "client_id": "preview.transcription",
            "center_x": 20.0,
            "content_width_points": 40.0,
        }
    )

    assert brightness == pytest.approx(0.82)
    assert pixel_calls == [
        (
            pixel_buffer,
            120,
            80,
            {
                "client_id": "preview.transcription",
                "center_x": 20.0,
                "content_width_points": 40.0,
            },
            compositor._screen,
        )
    ]
    assert windowserver_calls == []
    diagnostics = compositor.diagnostics_snapshot()
    assert diagnostics["brightness_samples"] == 1
    assert diagnostics["windowserver_brightness_samples"] == 0


def test_client_reports_shared_compositor_presented_count(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(411),
        content_view=object(),
    )
    assistant.publish(_snapshot("assistant.command", brightness=0.17))
    compositor = _FakeFullScreenCompositor.instances[0]

    compositor.presented_count = 3

    assert host.presented_count == 3
    assert assistant.presented_count == 3


def test_client_first_present_waits_for_current_config_on_resident_host(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    monkeypatch.setattr(
        fullscreen_compositor,
        "FullScreenCompositor",
        _ResidentFakeFullScreenCompositor,
    )
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(412),
        content_view=object(),
    )
    assistant.publish(_snapshot("assistant.command", brightness=0.17))
    compositor = _ResidentFakeFullScreenCompositor.instances[0]
    compositor._rendered_config_generation = compositor._config_generation - 1
    callbacks = []

    assistant.set_on_first_present(lambda: callbacks.append("presented"))

    assert callbacks == []
    assert compositor.config_present_callbacks == [
        (compositor._config_generation, compositor.config_present_callbacks[0][1])
    ]


def test_shared_host_and_client_expose_residency_diagnostics(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(421),
        content_view=object(),
    )
    assert assistant.publish(_snapshot("assistant.command", brightness=0.17))

    diagnostics = host.diagnostics_snapshot()
    client_diagnostics = assistant.diagnostics_snapshot()

    assert diagnostics["capture_fps"] == pytest.approx(30.0)
    assert diagnostics["display_link_ticks"] == 7
    assert diagnostics["presented_frames"] == 5
    assert diagnostics["duplicate_frames"] == 1
    assert diagnostics["skipped_frames"] == 2
    assert diagnostics["brightness_samples"] == 3
    assert diagnostics["avg_warp_to_drawable_ms"] == pytest.approx(0.4)
    assert client_diagnostics == diagnostics
    assert host.debug_snapshot()["diagnostics"] == diagnostics


def test_debug_snapshot_emits_frame_strip_manifest_with_transition_phase(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    assistant = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(431),
        content_view=object(),
    )
    assert assistant.publish(
        _snapshot(
            "assistant.command",
            brightness=0.17,
            optical_field={
                "caller_id": "assistant.command",
                "profile": "assistant_shell",
                "state": "materialize",
                "slot": "materialize",
                "disturbances": (),
            },
        )
    )

    frame_strips = host.debug_snapshot()["frame_strips"]

    assert frame_strips == [
        {
            "client_id": "assistant.command",
            "frame_index": 1,
            "generation": 1,
            "visible": True,
            "z_index": 0,
            "transition": {
                "phase": "materialize",
                "state": "materialize",
                "slot": "materialize",
            },
            "optical_field": {
                "caller_id": "assistant.command",
                "profile": "assistant_shell",
                "state": "materialize",
                "slot": "materialize",
                "disturbances": (),
            },
            "geometry": {
                "center_x": pytest.approx(11.0),
                "center_y": pytest.approx(20.0),
                "content_width_points": pytest.approx(300.0),
                "content_height_points": pytest.approx(80.0),
                "corner_radius_points": pytest.approx(16.0),
                "cut_radius_points": pytest.approx(16.0),
                "band_width_points": pytest.approx(8.0),
                "tail_width_points": pytest.approx(12.0),
            },
        }
    ]


def test_duplicate_client_id_on_same_display_replaces_snapshot_without_second_host(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    registry = fullscreen_compositor.OverlayCompositorRegistry()
    host = registry.host_for_screen(object())
    first = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(501),
        content_view=object(),
    )
    second = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(502),
        content_view=object(),
    )

    assert len(_FakeFullScreenCompositor.instances) == 1
    assert first.identity == second.identity
    first.publish(_snapshot("assistant.command", generation=1, brightness=0.1))
    second.publish(_snapshot("assistant.command", generation=2, brightness=0.9))

    rendered = host.render_snapshots()
    assert len(rendered) == 1
    assert rendered[0].generation == 2
    assert rendered[0].material.initial_brightness == pytest.approx(0.9)


def test_duplicate_client_registration_returns_same_live_handle(monkeypatch):
    fullscreen_compositor = _reset_fake_compositor(monkeypatch)
    registry = fullscreen_compositor.OverlayCompositorRegistry()
    screen = object()
    host = registry.host_for_screen(screen)

    first = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(511),
        content_view=object(),
    )
    second = host.register_client(
        _identity("assistant.command", host.display_id, "assistant"),
        window=_FakeWindow(512),
        content_view=object(),
    )

    assert second is first
    assert second.publish(_snapshot("assistant.command", generation=2, brightness=0.9))
    second.release()

    assert _FakeFullScreenCompositor.instances[0].stop_calls == 1
    assert registry.host_for_screen(screen) is host


def test_legacy_assistant_shell_config_preserves_absent_preview_warp_controls():
    from spoke.fullscreen_compositor import (
        OverlayClientIdentity,
        _snapshot_from_shell_config,
        _snapshot_to_shell_config,
    )

    identity = OverlayClientIdentity(
        client_id="assistant.command",
        display_id="display-1",
        role="assistant",
    )
    snapshot = _snapshot_from_shell_config(
        identity,
        {
            "center_x": 640.0,
            "center_y": 1160.0,
            "content_width_points": 616.0,
            "content_height_points": 96.0,
            "corner_radius_points": 16.0,
            "core_magnification": 1.55,
            "ring_amplitude_points": 29.48031496063,
            "tail_amplitude_points": 6.377952755906,
        },
        generation=3,
    )

    round_tripped = _snapshot_to_shell_config(snapshot)

    for key in (
        "bleed_zone_frac",
        "exterior_mix_width_points",
        "x_squeeze",
        "y_squeeze",
    ):
        assert key not in round_tripped


def test_overlay_compositor_session_exposes_refresh_brightness():
    from spoke.fullscreen_compositor import _OverlayCompositorSession

    calls = []

    host = SimpleNamespace(
        refresh_brightness_for_client=lambda client_id: calls.append(client_id),
        sampled_brightness_for_client=lambda client_id: 0.73,
    )
    session = _OverlayCompositorSession(host, "overlay:123")

    session.refresh_brightness()

    assert calls == ["overlay:123"]
    assert session.sampled_brightness == 0.73


def test_fullscreen_compositor_seeds_sampled_brightness_from_shell_config():
    from spoke.fullscreen_compositor import FullScreenCompositor

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._lock = threading.Lock()
    compositor._running = False
    compositor._capture_start_lock = threading.RLock()
    compositor._capture_attempt_generation = 0
    compositor._capture_attempt = None
    compositor._stream = None
    compositor._pipeline = SimpleNamespace(reset_temporal_state=lambda: None)
    compositor._sampled_brightness = 0.5
    compositor._create_fullscreen_window = lambda: None
    compositor._start_capture_async = lambda **kwargs: None
    compositor._start_display_link = lambda: None

    assert compositor.start({"initial_brightness": 0.08})

    assert compositor.sampled_brightness == 0.08


def test_fullscreen_compositor_start_returns_before_capture_completion():
    from spoke.fullscreen_compositor import FullScreenCompositor

    capture_entered = threading.Event()
    release_capture = threading.Event()

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._lock = threading.Lock()
    compositor._running = False
    compositor._capture_start_lock = threading.RLock()
    compositor._capture_attempt_generation = 0
    compositor._capture_attempt = None
    compositor._stream = None
    compositor._pipeline = SimpleNamespace(reset_temporal_state=lambda: None)
    compositor._sampled_brightness = 0.5
    compositor._create_fullscreen_window = lambda: None
    compositor._start_display_link = lambda: None

    def blocking_capture_start(attempt):
        capture_entered.set()
        release_capture.wait(timeout=0.5)

    compositor._start_capture = blocking_capture_start

    started_at = time.monotonic()
    try:
        assert compositor.start({"initial_brightness": 0.08})
        elapsed = time.monotonic() - started_at
        assert capture_entered.wait(timeout=0.1)
        assert elapsed < 0.1
    finally:
        release_capture.set()


def test_optical_witness_receipts_are_settled_and_generation_deduplicated(monkeypatch, tmp_path):
    import spoke.fullscreen_compositor as compositor_module
    from spoke.fullscreen_compositor import FullScreenCompositor, _CaptureStartAttempt

    monkeypatch.setenv("SPOKE_COMMAND_OVERLAY_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    events = []
    monkeypatch.setattr(
        compositor_module,
        "enqueue_command_overlay_trace",
        lambda event, **details: events.append((event, details)),
    )
    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._lock = threading.Lock()
    compositor._capture_start_lock = threading.RLock()
    compositor._capture_attempt_generation = 2
    compositor._capture_attempt = _CaptureStartAttempt(generation=2, state="started")
    compositor._last_optical_witness_receipts = {}
    compositor._presented_count = 9
    config = {
        "client_id": "spoke.teleporter",
        "generation": 4,
        "visible": True,
        "optical_field": {"state": "rest", "transition_phase": "rest"},
        "warp_mode": 1.0,
    }

    compositor._record_optical_witness_presents(
        [config], frame_generation=19, config_generation=8,
        warp_dispatches_by_client={
            "spoke.teleporter": {
                "dispatch_count": 1, "skip_reason": None,
                "composited_to_drawable_texture": True,
            }
        },
    )
    compositor._record_optical_witness_presents(
        [config], frame_generation=20, config_generation=8,
        warp_dispatches_by_client={
            "spoke.teleporter": {
                "dispatch_count": 1, "skip_reason": None,
                "composited_to_drawable_texture": True,
            }
        },
    )
    compositor._capture_attempt_generation = 3
    compositor._capture_attempt = _CaptureStartAttempt(generation=3, state="started")
    compositor._record_optical_witness_presents(
        [config], frame_generation=21, config_generation=8
    )
    compositor._record_optical_witness_presents(
        [dict(config, generation=5)], frame_generation=22, config_generation=9
    )
    compositor._record_optical_witness_presents(
        [dict(config, optical_field={"state": "materialize"})],
        frame_generation=23,
        config_generation=10,
    )

    assert len(events) == 4
    assert events[0][0] == "optical.witness.present"
    assert events[0][1]["consumer_id"] == "spoke.teleporter"
    assert events[0][1]["requested_config_generation"] == 8
    assert events[0][1]["rendered_frame_generation"] == 19
    assert events[0][1]["warp_applied"] is True
    assert events[0][1]["warp_dispatch_count"] == 1
    assert events[1][1]["capture_attempt_generation"] == 3
    assert events[2][1]["client_generation"] == 5
    assert events[3][1]["transition_phase"] == "materialize"


def test_optical_witness_receipt_dedup_tracks_dispatch_outcome(monkeypatch, tmp_path):
    import spoke.fullscreen_compositor as compositor_module
    from spoke.fullscreen_compositor import FullScreenCompositor

    monkeypatch.setenv("SPOKE_COMMAND_OVERLAY_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    events = []
    monkeypatch.setattr(
        compositor_module,
        "enqueue_command_overlay_trace",
        lambda event, **details: events.append((event, details)),
    )
    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._lock = threading.Lock()
    compositor._capture_start_lock = threading.RLock()
    compositor._capture_attempt_generation = 1
    compositor._capture_attempt = None
    compositor._last_optical_witness_receipts = {}
    compositor._presented_count = 1
    config = {
        "client_id": "spoke.teleporter", "generation": 1, "visible": True,
        "optical_field": {"state": "materialize"},
    }

    compositor._record_optical_witness_presents(
        [config], frame_generation=7, config_generation=2,
        warp_dispatches_by_client={"spoke.teleporter": {
            "dispatch_count": 0, "skip_reason": "empty_dispatch_box",
            "composited_to_drawable_texture": False,
        }},
    )
    compositor._record_optical_witness_presents(
        [config], frame_generation=8, config_generation=2,
        warp_dispatches_by_client={"spoke.teleporter": {
            "dispatch_count": 1, "skip_reason": None,
            "composited_to_drawable_texture": True,
        }},
    )

    assert len(events) == 2
    assert events[0][1]["warp_applied"] is False
    assert events[1][1]["warp_applied"] is True


def test_optical_witness_records_visible_transition_phases(monkeypatch, tmp_path):
    import spoke.fullscreen_compositor as compositor_module
    from spoke.fullscreen_compositor import FullScreenCompositor

    monkeypatch.setenv("SPOKE_COMMAND_OVERLAY_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    events = []
    monkeypatch.setattr(
        compositor_module,
        "enqueue_command_overlay_trace",
        lambda event, **details: events.append((event, details)),
    )
    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._lock = threading.Lock()
    compositor._capture_start_lock = threading.RLock()
    compositor._capture_attempt_generation = 1
    compositor._capture_attempt = None
    compositor._last_optical_witness_receipts = {}
    compositor._presented_count = 1

    compositor._record_optical_witness_presents(
        [{
            "client_id": "spoke.teleporter", "generation": 1, "visible": True,
            "optical_field": {"state": "materializing", "transition_phase": "materialize"},
        }],
        frame_generation=4, config_generation=2,
        warp_dispatches_by_client={
            "spoke.teleporter": {
                "dispatch_count": 1, "skip_reason": None,
                "composited_to_drawable_texture": True,
            }
        },
    )

    assert len(events) == 1
    assert events[0][1]["transition_phase"] == "materialize"


def test_optical_witness_attributes_shared_dispatches_per_client(monkeypatch, tmp_path):
    import spoke.fullscreen_compositor as compositor_module
    from spoke.fullscreen_compositor import FullScreenCompositor

    monkeypatch.setenv("SPOKE_COMMAND_OVERLAY_TRACE_PATH", str(tmp_path / "trace.jsonl"))
    events = []
    monkeypatch.setattr(
        compositor_module,
        "enqueue_command_overlay_trace",
        lambda event, **details: events.append((event, details)),
    )
    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._lock = threading.Lock()
    compositor._capture_start_lock = threading.RLock()
    compositor._capture_attempt_generation = 1
    compositor._capture_attempt = None
    compositor._last_optical_witness_receipts = {}
    compositor._presented_count = 2
    configs = [
        {"client_id": "spoke.teleporter", "generation": 1, "visible": True,
         "optical_field": {"transition_phase": "rest"}},
        {"client_id": "perceptasia.throughglass", "generation": 1, "visible": True,
         "optical_field": {"transition_phase": "rest"}},
    ]

    compositor._record_optical_witness_presents(
        configs,
        frame_generation=8,
        config_generation=5,
        warp_dispatches_by_client={
            "spoke.teleporter": {
                "dispatch_count": 2, "skip_reason": None,
                "composited_to_drawable_texture": True,
            },
            "perceptasia.throughglass": {
                "dispatch_count": 0, "skip_reason": "empty_dispatch_box",
                "composited_to_drawable_texture": False,
            },
        },
    )
    compositor._record_optical_witness_presents(
        configs,
        frame_generation=9,
        config_generation=5,
        warp_dispatches_by_client={
            "spoke.teleporter": {
                "dispatch_count": 2, "skip_reason": None,
                "composited_to_drawable_texture": True,
            },
            "perceptasia.throughglass": {
                "dispatch_count": 1, "skip_reason": None,
                "composited_to_drawable_texture": True,
            },
        },
    )

    assert events[0][1]["warp_applied"] is True
    assert events[0][1]["warp_dispatch_count"] == 2
    assert events[0][1]["warp_skip_reason"] is None
    assert events[1][1]["warp_applied"] is False
    assert events[1][1]["warp_dispatch_count"] == 0
    assert events[1][1]["warp_skip_reason"] == "empty_dispatch_box"
    assert len(events) == 3
    assert events[2][1]["consumer_id"] == "perceptasia.throughglass"
    assert events[2][1]["warp_dispatch_count"] == 1


def test_optical_witness_receipts_are_disabled_without_trace_path(monkeypatch, tmp_path):
    from spoke.fullscreen_compositor import FullScreenCompositor

    monkeypatch.delenv("SPOKE_COMMAND_OVERLAY_TRACE_PATH", raising=False)
    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._record_optical_witness_presents(
        [{"client_id": "spoke.teleporter", "visible": True}],
        frame_generation=1,
        config_generation=1,
    )

    assert not (tmp_path / "trace.jsonl").exists()


def test_capture_start_state_resets_before_replacement_setup_runs(monkeypatch):
    from spoke.fullscreen_compositor import FullScreenCompositor, _CaptureStartAttempt

    threads = []

    class DeferredThread:
        def __init__(self, *, target, **kwargs):
            self.target = target
            self.kwargs = kwargs
            threads.append(self)

        def start(self):
            return None

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._capture_start_lock = threading.RLock()
    previous = _CaptureStartAttempt(generation=1, state="started")
    previous.event.set()
    compositor._capture_attempt_generation = 1
    compositor._capture_attempt = previous
    compositor._stream = None
    monkeypatch.setattr(threading, "Thread", DeferredThread)

    compositor._start_capture_async()

    assert len(threads) == 1
    assert compositor.capture_start_state == "pending"
    assert compositor.capture_attempt_generation == 2


def test_stale_capture_start_exception_cannot_fail_or_stop_replacement(monkeypatch):
    from spoke.fullscreen_compositor import FullScreenCompositor

    threads = []
    scheduled_stops = []

    class DeferredThread:
        def __init__(self, *, target, args=(), **kwargs):
            self.target = target
            self.args = args
            threads.append(self)

        def start(self):
            return None

        def run(self):
            self.target(*self.args)

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._capture_start_lock = threading.RLock()
    compositor._capture_attempt_generation = 0
    compositor._capture_attempt = None
    compositor._capture_state_callback = None
    compositor._stream = None
    compositor._stream = None
    compositor._stream_output = None
    compositor._stream_renderer_proxy = None
    compositor._stream_handler_queue = None
    compositor._capture_thread = None
    compositor._running = True
    compositor._lock = threading.Lock()
    compositor._latest_iosurface = None
    compositor._latest_pixel_buffer = None
    compositor._presented_count = 0
    compositor._frame_count = 0
    compositor._stop_display_link = lambda: None
    compositor._stop_capture = lambda: None
    compositor._destroy_fullscreen_window = lambda: None
    compositor._schedule_stop_after_capture_failure = lambda *args: scheduled_stops.append(True)
    starts = []

    def capture_start(attempt):
        starts.append(attempt)
        if attempt.generation == 1:
            raise RuntimeError("stale setup failure")

    compositor._start_capture = capture_start
    monkeypatch.setattr(threading, "Thread", DeferredThread)

    compositor._start_capture_async()
    compositor.stop()
    compositor._start_capture_async()
    threads[1].run()
    threads[0].run()

    assert compositor.capture_start_state == "pending"
    assert compositor.capture_start_error is None
    assert scheduled_stops == []


def test_host_capture_failure_is_not_started_and_next_publish_retries(monkeypatch):
    import spoke.fullscreen_compositor as fullscreen_compositor

    callbacks = []

    class AsyncCompositor:
        def __init__(self, screen):
            self.start_configs = []
            self.updated_configs = []
            self.callbacks = []
            callbacks.append(self)

        def start(self, shell_config, *, on_capture_state=None):
            self.start_configs.append(dict(shell_config))
            self.callbacks.append(on_capture_state)
            if on_capture_state is not None:
                on_capture_state("pending", None)
            return True

        def complete(self, index, state, error=None):
            callback = self.callbacks[index]
            if callback is not None:
                callback(state, error)

        def update_shell_configs(self, shell_configs):
            self.updated_configs.append([dict(config) for config in shell_configs])

        def set_excluded_window_ids(self, window_ids):
            return None

        def stop(self):
            return None

    fullscreen_compositor._shared_overlay_hosts.clear()
    monkeypatch.setattr(fullscreen_compositor, "FullScreenCompositor", AsyncCompositor)
    host = fullscreen_compositor.OverlayCompositorRegistry().host_for_screen(object())
    client = host.register_client(
        _identity("spoke.teleporter", host.display_id, "hud"),
        window=_FakeWindow(701),
        content_view=object(),
    )
    config = {
        "center_x": 30.0,
        "center_y": 20.0,
        "content_width_points": 160.0,
        "content_height_points": 60.0,
        "visible": True,
    }

    assert client.update_shell_config(config)
    compositor = callbacks[0]
    assert host._started is False

    compositor.complete(0, "failed", "SCK denied")
    assert host._started is False
    assert client.update_shell_config({**config, "center_x": 31.0})
    assert len(compositor.start_configs) == 2

    compositor.complete(1, "started")
    assert host._started is True


def test_host_capture_state_fanout_serializes_with_client_release():
    from spoke.fullscreen_compositor import OverlayCompositorHost

    iteration_paused = threading.Event()
    resume_iteration = threading.Event()
    release_lock_attempted = threading.Event()
    received = []
    callback_errors = []

    class ObservedRLock:
        def __init__(self):
            self._lock = threading.RLock()

        def __enter__(self):
            if threading.current_thread().name == "release-client":
                release_lock_attempted.set()
            self._lock.acquire()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            self._lock.release()

    class PausingClients(dict):
        def values(self):
            values = super().values()

            def paused_values():
                iterator = iter(values)
                yield next(iterator)
                iteration_paused.set()
                if not resume_iteration.wait(timeout=2):
                    raise AssertionError("test did not resume observer snapshot")
                yield from iterator

            return paused_values()

    host = OverlayCompositorHost.__new__(OverlayCompositorHost)
    host._state_lock = ObservedRLock()
    host._start_generation = 4
    host._capture_state = "pending"
    host._start_pending = True
    host._started = False
    host._registry_key = "display-1"
    host._sync_host = lambda: True
    host._clients = PausingClients({
        "teleporter": {"on_capture_state": lambda state, error: received.append(("teleporter", state))},
        "sibling": {"on_capture_state": lambda state, error: received.append(("sibling", state))},
    })

    def publish_started():
        try:
            host._on_capture_state(4, "started")
        except BaseException as exc:
            callback_errors.append(exc)

    callback_thread = threading.Thread(target=publish_started)
    callback_thread.start()
    assert iteration_paused.wait(timeout=2)

    def release_teleporter():
        host.release_client("teleporter")

    release_thread = threading.Thread(target=release_teleporter, name="release-client")
    release_thread.start()
    lock_attempt_observed = release_lock_attempted.wait(timeout=2)
    resume_iteration.set()
    callback_thread.join(timeout=2)
    release_thread.join(timeout=2)

    assert lock_attempt_observed
    assert not callback_thread.is_alive()
    assert not release_thread.is_alive()
    assert callback_errors == []
    assert sorted(received) == [("sibling", "started"), ("teleporter", "started")]
    assert host.capture_start_state == "started"
    assert host._started is True


def test_host_capture_state_omits_removed_observers_and_keeps_siblings_after_callback_error():
    from spoke.fullscreen_compositor import OverlayCompositorHost

    received = []
    host = OverlayCompositorHost.__new__(OverlayCompositorHost)
    host._state_lock = threading.RLock()
    host._start_generation = 2
    host._capture_state = "pending"
    host._start_pending = True
    host._started = False
    host._registry_key = "display-1"
    host._sync_host = lambda: True

    def fail_observer(state, error):
        raise RuntimeError("observer failed")

    host._clients = {
        "removed": {"on_capture_state": lambda state, error: received.append("removed")},
        "failing": {"on_capture_state": fail_observer},
        "sibling": {"on_capture_state": lambda state, error: received.append(state)},
    }

    host.release_client("removed")
    host._on_capture_state(2, "started")

    assert received == ["started"]
    assert host._started is True


def test_registering_observer_on_started_host_delivers_current_acknowledgment_once():
    from spoke.fullscreen_compositor import OverlayCompositorHost

    received = []
    host = OverlayCompositorHost.__new__(OverlayCompositorHost)
    host._state_lock = threading.RLock()
    host._capture_state = "started"
    host._start_pending = False
    host._started = True
    host._start_generation = 3
    host._display_id = 1
    host._compositor = SimpleNamespace(capture_start_error=None)
    host._clients = {}

    host.register_client(
        _identity("late-client", host.display_id, "hud"),
        window=_FakeWindow(702),
        content_view=object(),
        on_capture_state=lambda state, error: received.append((state, error)),
    )

    assert received == [("started", None)]


def test_failed_capture_attempt_releases_stopped_stream_references():
    from spoke.fullscreen_compositor import FullScreenCompositor, _CaptureStartAttempt

    class Stream:
        def __init__(self):
            self.stop_requests = 0

        def stopCaptureWithCompletionHandler_(self, callback):
            self.stop_requests += 1

    stream = Stream()
    attempt = _CaptureStartAttempt(
        generation=1, state="failed", error=RuntimeError("SCK denied"), stream=stream
    )
    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._capture_start_lock = threading.RLock()
    compositor._capture_attempt = attempt
    compositor._stream = stream
    compositor._capture_filter_applied_stream = stream
    compositor._capture_filter_applied_signature = frozenset()
    compositor._capture_filter_update_in_flight = None
    compositor._capture_filter_refresh_requested = threading.Event()
    compositor._stream_output = object()
    compositor._stream_renderer_proxy = object()
    compositor._stream_handler_queue = object()
    compositor._capture_content = object()
    compositor._capture_display = object()
    compositor._running = True
    compositor._stop_display_link = lambda: None
    compositor._destroy_fullscreen_window = lambda: None
    compositor._lock = threading.Lock()
    compositor._latest_iosurface = object()
    compositor._latest_pixel_buffer = object()
    compositor._publish_capture_state = lambda current: None

    compositor._finish_capture_failure(attempt)

    assert attempt.stream is None
    assert stream.stop_requests == 1
    assert compositor._stream is None
    assert compositor._stream_output is None
    assert compositor._stream_renderer_proxy is None
    assert compositor._stream_handler_queue is None
    assert compositor._capture_content is None
    assert compositor._capture_display is None


def test_fullscreen_capture_start_failure_is_visible_to_optical_diagnostics():
    from spoke.fullscreen_compositor import FullScreenCompositor

    scheduled_stops = []
    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    from spoke.fullscreen_compositor import _CaptureStartAttempt
    compositor._capture_start_lock = threading.RLock()
    attempt = _CaptureStartAttempt(generation=1)
    compositor._capture_attempt = attempt
    compositor._start_capture = lambda current: (_ for _ in ()).throw(RuntimeError("bridge unavailable"))
    compositor._schedule_stop_after_capture_failure = lambda current: scheduled_stops.append(current)

    compositor._run_capture_start(attempt)

    assert compositor.capture_start_state == "failed"
    assert compositor.capture_start_error == "bridge unavailable"
    assert attempt.event.is_set()
    assert scheduled_stops == [attempt]


def test_late_screen_capture_start_callback_cannot_resurrect_a_stopped_compositor():
    from spoke.fullscreen_compositor import FullScreenCompositor, _CaptureStartAttempt

    class Stream:
        def __init__(self):
            self.stop_requests = 0

        def stopCaptureWithCompletionHandler_(self, callback):
            self.stop_requests += 1

    stream = Stream()
    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._capture_start_lock = threading.RLock()
    attempt = _CaptureStartAttempt(generation=1, state="cancelled")
    attempt.event.set()
    replacement = _CaptureStartAttempt(generation=2)
    replacement_stream = Stream()
    replacement.stream = replacement_stream
    compositor._capture_attempt = replacement
    compositor._stream = replacement_stream

    compositor._capture_start_completed(attempt, stream, None, 80, 60)

    assert compositor.capture_start_state == "pending"
    assert attempt.event.is_set()
    assert stream.stop_requests == 1
    assert compositor._stream is replacement_stream
    assert replacement.stream is replacement_stream


@pytest.mark.parametrize(("completion_error", "expected_state"), [(None, "started"), ("SCK denied", "failed")])
@pytest.mark.parametrize("empty_content_responses", [0, 1, 8])
@pytest.mark.parametrize(
    ("requested_ids", "available_ids", "expected_applied_ids"),
    [
        (set(), set(), frozenset()),
        ({41}, set(), frozenset()),
        ({41}, {41}, frozenset({41})),
    ],
)
def test_screen_capture_start_acknowledgment_is_async_and_truthful(
    monkeypatch,
    completion_error,
    expected_state,
    empty_content_responses,
    requested_ids,
    available_ids,
    expected_applied_ids,
):
    import importlib

    compositor_module = importlib.import_module("spoke.fullscreen_compositor")
    backdrop_stream = importlib.import_module("spoke.backdrop_stream")
    FullScreenCompositor = compositor_module.FullScreenCompositor

    class Factory:
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

    class ContentFilter(Factory):
        def initWithDisplay_excludingWindows_(self, display, excluded):
            self.excluded_ids = frozenset(int(window.windowID()) for window in excluded)
            return self

    class StreamConfiguration(Factory):
        def __getattr__(self, name):
            if name.startswith("set"):
                return lambda value: None
            raise AttributeError(name)

    class Stream(Factory):
        def initWithFilter_configuration_delegate_(self, content_filter, config, delegate):
            self.initial_excluded_ids = content_filter.excluded_ids
            return self

        def addStreamOutput_type_sampleHandlerQueue_error_(self, *args):
            return True

        def startCaptureWithCompletionHandler_(self, callback):
            self.completion = callback

    class StreamOutput(Factory):
        def initWithRenderer_(self, renderer):
            return self

    class Display:
        def frame(self):
            return SimpleNamespace(size=SimpleNamespace(width=80, height=60))

    class Window:
        def __init__(self, window_id):
            self._window_id = window_id

        def windowID(self):
            return self._window_id

    class Screen:
        def backingScaleFactor(self):
            return 2.0

    class AttemptEvent:
        def __init__(self):
            self.is_set_value = False
            self.waits = []

        def wait(self, timeout=None):
            self.waits.append(timeout)
            return self.is_set_value

        def is_set(self):
            return self.is_set_value

        def set(self):
            self.is_set_value = True

    display = Display()
    content = SimpleNamespace(windows=lambda: [Window(value) for value in available_ids])
    bridge = {
        "SCContentFilter": ContentFilter,
        "SCStreamConfiguration": StreamConfiguration,
        "SCStream": Stream,
        "SCStreamOutputTypeScreen": 0,
    }
    monkeypatch.setattr(compositor_module, "_load_screencapturekit_bridge", lambda: bridge)
    monkeypatch.setattr(compositor_module, "_configure_stream_frame_interval", lambda config: None)
    monkeypatch.setattr(compositor_module, "_build_stream_output_class", lambda: None)
    monkeypatch.setattr(compositor_module, "_make_stream_handler_queue", lambda name: object())
    monkeypatch.setattr(compositor_module, "_CompositorRendererProxy", lambda *args, **kwargs: object())
    monkeypatch.setattr(backdrop_stream, "_ScreenCaptureKitStreamOutput", StreamOutput, raising=False)
    monkeypatch.setattr(
        backdrop_stream,
        "_screen_display_id",
        lambda screen: 1,
        raising=False,
    )
    scheduled_stops = []

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._screen = Screen()
    from spoke.fullscreen_compositor import _CaptureStartAttempt
    compositor._capture_start_lock = threading.RLock()
    attempt = _CaptureStartAttempt(generation=1)
    attempt.event = AttemptEvent()
    compositor._capture_attempt = attempt
    compositor._stream = None
    compositor._stream_output = None
    compositor._stream_renderer_proxy = None
    compositor._stream_handler_queue = None
    compositor._capture_content = None
    compositor._capture_display = None
    compositor._extra_excluded_ids = set(requested_ids)
    compositor._capture_filter_refresh_generation = 0
    compositor._capture_filter_refresh_requested = threading.Event()
    compositor._capture_filter_refresh_thread = None
    compositor._capture_filter_applied_stream = None
    compositor._capture_filter_applied_signature = None
    compositor._capture_filter_applied_generation = 0
    compositor._capture_filter_update_in_flight = None
    compositor._capture_filter_update_token = 0
    shareable_content_calls = []

    def fetch_shareable_content(bridge, attempt=None):
        shareable_content_calls.append(attempt)
        if len(shareable_content_calls) <= empty_content_responses:
            return None
        return content

    compositor._fetch_shareable_content = fetch_shareable_content
    compositor._match_display = lambda content: display
    compositor._excluded_windows = lambda content, *, extra_excluded_ids=None: [
        window
        for window in content.windows()
        if int(window.windowID()) in (extra_excluded_ids or set())
    ]
    compositor._schedule_stop_after_capture_failure = lambda current: scheduled_stops.append(current)
    compositor._run_capture_start(attempt)

    stream = compositor._stream
    assert isinstance(stream, Stream)
    assert shareable_content_calls == [attempt] * (empty_content_responses + 1)
    expected_delays = []
    retry_delay = compositor_module._SCK_START_RETRY_BASE_SECONDS
    for _ in range(empty_content_responses):
        expected_delays.append(retry_delay)
        retry_delay = min(retry_delay * 2.0, compositor_module._SCK_START_RETRY_MAX_SECONDS)
    assert attempt.event.waits == pytest.approx(expected_delays)
    assert stream.initial_excluded_ids == expected_applied_ids
    assert compositor._capture_filter_applied_signature == expected_applied_ids
    assert compositor.capture_start_state == "pending"
    stream.completion(completion_error)
    assert compositor.capture_start_state == expected_state
    assert attempt.event.is_set()
    assert (compositor.capture_start_error is not None) is (completion_error is not None)
    assert scheduled_stops == ([attempt] if completion_error is not None else [])


def test_capture_start_empty_content_backoff_stops_with_its_cancelled_attempt():
    import importlib

    compositor_module = importlib.import_module("spoke.fullscreen_compositor")
    from spoke.fullscreen_compositor import FullScreenCompositor, _CaptureStartAttempt

    class AttemptEvent:
        def __init__(self, attempt):
            self.attempt = attempt
            self.wait_count = 0

        def wait(self, timeout=None):
            self.wait_count += 1
            self.attempt.state = "cancelled"
            return True

        def set(self):
            pass

        def is_set(self):
            return True

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._capture_start_lock = threading.RLock()
    attempt = _CaptureStartAttempt(generation=1)
    attempt.event = AttemptEvent(attempt)
    compositor._capture_attempt = attempt
    calls = []

    def unavailable(current):
        calls.append(current)
        raise compositor_module._ShareableContentUnavailableError("empty shareable-content response")

    compositor._start_capture = unavailable
    compositor._run_capture_start(attempt)

    assert calls == [attempt]
    assert attempt.event.wait_count == 1
    assert attempt.state == "cancelled"


def test_fullscreen_compositor_skips_display_link_when_frame_and_config_unchanged():
    from spoke.fullscreen_compositor import FullScreenCompositor

    class Layer:
        def __init__(self):
            self.drawable_calls = 0

        def nextDrawable(self):
            self.drawable_calls += 1
            return object()

    pipeline_calls = []
    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._running = True
    compositor._lock = threading.Lock()
    compositor._latest_iosurface = object()
    compositor._latest_width = 100
    compositor._latest_height = 50
    compositor._latest_frame_generation = 1
    compositor._shell_configs = [{"content_width_points": 40, "center_x": 20}]
    compositor._config_generation = 1
    compositor._rendered_frame_generation = 1
    compositor._rendered_config_generation = 1
    compositor._frame_count = 0
    compositor._interval_frame_count = 0
    compositor._interval_presented = 0
    compositor._last_report_time = time.monotonic()
    compositor._last_drawable_size = (100, 50)
    compositor._presented_count = 0
    compositor._metal_layer = Layer()
    compositor._pipeline = SimpleNamespace(
        warp_to_drawable=lambda *args, **kwargs: pipeline_calls.append((args, kwargs)) or True
    )

    compositor._on_display_link()

    assert compositor._metal_layer.drawable_calls == 0
    assert pipeline_calls == []
    assert compositor._frame_count == 0


def test_fullscreen_compositor_renders_duplicate_frames_when_shell_requests_continuity():
    from spoke.fullscreen_compositor import FullScreenCompositor

    class Layer:
        def __init__(self):
            self.drawable_calls = 0
            self.drawable_size = None

        def setDrawableSize_(self, size):
            self.drawable_size = size

        def nextDrawable(self):
            self.drawable_calls += 1
            return object()

    pipeline_calls = []
    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._running = True
    compositor._lock = threading.Lock()
    compositor._latest_iosurface = object()
    compositor._latest_width = 100
    compositor._latest_height = 50
    compositor._latest_frame_generation = 1
    compositor._shell_configs = [
        {
            "content_width_points": 40,
            "center_x": 20,
            "continuous_present": True,
        }
    ]
    compositor._config_generation = 1
    compositor._rendered_frame_generation = 1
    compositor._rendered_config_generation = 1
    compositor._frame_count = 0
    compositor._interval_frame_count = 0
    compositor._interval_presented = 0
    compositor._last_report_time = time.monotonic()
    compositor._last_drawable_size = (100, 50)
    compositor._presented_count = 0
    compositor._metal_layer = Layer()
    compositor._pipeline = SimpleNamespace(
        warp_to_drawable=lambda *args, **kwargs: pipeline_calls.append((args, kwargs)) or True
    )

    compositor._on_display_link()

    assert compositor._metal_layer.drawable_calls == 1
    assert len(pipeline_calls) == 1
    assert compositor._presented_count == 1


def test_fullscreen_compositor_renders_when_config_changes_without_new_frame():
    from spoke.fullscreen_compositor import FullScreenCompositor

    class Layer:
        def __init__(self):
            self.drawable_calls = 0
            self.drawable_size = None

        def setDrawableSize_(self, size):
            self.drawable_size = size

        def nextDrawable(self):
            self.drawable_calls += 1
            return object()

    pipeline_calls = []
    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._running = True
    compositor._lock = threading.Lock()
    compositor._latest_iosurface = object()
    compositor._latest_width = 100
    compositor._latest_height = 50
    compositor._latest_frame_generation = 1
    compositor._shell_configs = [{"content_width_points": 40, "center_x": 20}]
    compositor._config_generation = 2
    compositor._rendered_frame_generation = 1
    compositor._rendered_config_generation = 1
    compositor._frame_count = 0
    compositor._interval_frame_count = 0
    compositor._interval_presented = 0
    compositor._last_report_time = time.monotonic()
    compositor._last_drawable_size = (0, 0)
    compositor._presented_count = 0
    compositor._metal_layer = Layer()
    compositor._pipeline = SimpleNamespace(
        warp_to_drawable=lambda *args, **kwargs: pipeline_calls.append((args, kwargs)) or True
    )

    compositor._on_display_link()

    assert compositor._metal_layer.drawable_calls == 1
    assert len(pipeline_calls) == 1
    assert compositor._rendered_frame_generation == 1
    assert compositor._rendered_config_generation == 2


def test_fullscreen_compositor_observes_drawable_before_submission(monkeypatch):
    import spoke.fullscreen_compositor as compositor_module
    from spoke.fullscreen_compositor import FullScreenCompositor

    monkeypatch.setenv("SPOKE_COMPOSITOR_PRESENTATION_TIMING", "1")
    clock = [100.0]
    records = []
    monkeypatch.setattr(compositor_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        compositor_module, "enqueue_command_overlay_trace",
        lambda event, **record: records.append(record) if event == "compositor.drawable.presentation" else None,
    )
    class Drawable:
        callback = None

        def addPresentedHandler_(self, callback):
            self.callback = callback

        def presentedTime(self):
            return 100.06

    drawable = Drawable()
    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._running = True
    compositor._lock = threading.Lock()
    compositor._latest_iosurface = object()
    compositor._latest_width, compositor._latest_height = 100, 50
    compositor._latest_frame_generation = 4
    compositor._latest_source_display_seconds = 99.99
    compositor._last_capture_frame_at = 99.995
    compositor._shell_configs = [{"content_width_points": 40, "center_x": 20}]
    compositor._config_generation = 2
    compositor._rendered_frame_generation = compositor._rendered_config_generation = -1
    compositor._frame_count = compositor._interval_frame_count = compositor._interval_presented = 0
    compositor._last_report_time = time.monotonic()
    compositor._last_drawable_size = (100, 50)
    compositor._presented_count = 0
    compositor._metal_layer = SimpleNamespace(nextDrawable=lambda: drawable)
    def submit(*args, **kwargs):
        assert drawable.callback is not None
        assert compositor.diagnostics_snapshot()["displayed_frames"] == 0
        clock[0] += 0.05  # Controlled encoding delay before the fixture's commit boundary.
        return True
    compositor._pipeline = SimpleNamespace(warp_to_drawable=submit)
    compositor._on_display_link()
    assert compositor.diagnostics_snapshot()["submitted_frames"] == 1
    assert compositor.diagnostics_snapshot()["displayed_frames"] == 0
    drawable.callback(drawable)
    assert compositor.diagnostics_snapshot()["displayed_frames"] == 1
    assert compositor.diagnostics_snapshot()["avg_source_age_ms"] == pytest.approx(70)
    assert records[-1]["pre_encode_monotonic_seconds"] == 100.0
    assert clock[0] == pytest.approx(100.05)
    assert "submitted_monotonic_seconds" not in records[-1]


def test_fullscreen_compositor_configures_bounded_sck_frame_interval():
    from spoke.fullscreen_compositor import _configure_stream_frame_interval

    class Config:
        def __init__(self):
            self.frame_intervals = []

        def setMinimumFrameInterval_(self, value):
            self.frame_intervals.append(value)

    config = Config()

    _configure_stream_frame_interval(config)

    assert config.frame_intervals == [(1, 30, 0, 0)]


def test_fullscreen_compositor_ignores_duplicate_shell_config_updates():
    from spoke.fullscreen_compositor import FullScreenCompositor

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._lock = threading.Lock()
    compositor._shell_configs = [{"center_x": 12.0, "min_brightness": 0.25}]
    compositor._config_generation = 3

    compositor.update_shell_configs([{"center_x": 12.0, "min_brightness": 0.25}])
    compositor.update_shell_config_key("min_brightness", 0.25)

    assert compositor._config_generation == 3


def test_fullscreen_compositor_records_residency_diagnostics(monkeypatch):
    import spoke.fullscreen_compositor as fullscreen_compositor

    from spoke.fullscreen_compositor import FullScreenCompositor

    class Layer:
        def __init__(self):
            self.drawable_calls = 0
            self.drawable_size = None

        def setDrawableSize_(self, size):
            self.drawable_size = size

        def nextDrawable(self):
            self.drawable_calls += 1
            return object()

    class Pipeline:
        def __init__(self):
            self.warp_calls = 0

        def warp_to_drawable(self, *args, **kwargs):
            self.warp_calls += 1
            return True

        def diagnostics_snapshot(self):
            return {
                "drawable_copy_frames": self.warp_calls,
                "drawable_copy_pixels": self.warp_calls * 5_000,
                "mip_generation_frames": self.warp_calls,
                "mip_generation_source_pixels": self.warp_calls * 5_000,
                "warp_dispatch_pixels": self.warp_calls * 231,
            }

    now = [1.0]

    def monotonic():
        now[0] += 0.01
        return now[0]

    monkeypatch.setattr(fullscreen_compositor.time, "monotonic", monotonic)

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._running = True
    compositor._lock = threading.Lock()
    compositor._latest_iosurface = None
    compositor._latest_pixel_buffer = None
    compositor._latest_width = 0
    compositor._latest_height = 0
    compositor._latest_frame_generation = 0
    compositor._shell_configs = [{"content_width_points": 40, "center_x": 20}]
    compositor._config_generation = 1
    compositor._rendered_frame_generation = 0
    compositor._rendered_config_generation = 1
    compositor._frame_count = 0
    compositor._interval_frame_count = 0
    compositor._interval_presented = 0
    compositor._last_report_time = 0.0
    compositor._last_drawable_size = (0, 0)
    compositor._presented_count = 0
    compositor._sampled_brightness = 0.5
    compositor._metal_layer = Layer()
    compositor._pipeline = Pipeline()
    compositor._sample_iosurface_brightness = (
        lambda _iosurface, _w, _h, _config, _pixel_buffer=None: setattr(
            compositor, "_sampled_brightness", 0.7
        )
    )

    compositor.submit_iosurface(object(), width=100, height=50, pixel_buffer=object())
    compositor._on_display_link()
    compositor._on_display_link()
    compositor.submit_iosurface(object(), width=100, height=50, pixel_buffer=object())
    compositor.submit_iosurface(object(), width=100, height=50, pixel_buffer=object())
    compositor._on_display_link()
    assert compositor.sample_brightness_for_config({"initial_brightness": 0.7}) == pytest.approx(0.7)

    diagnostics = compositor.diagnostics_snapshot()

    assert diagnostics["capture_frames"] == 3
    assert diagnostics["capture_fps"] > 0.0
    assert diagnostics["display_link_ticks"] == 3
    assert diagnostics["display_link_fps"] > 0.0
    assert diagnostics["presented_frames"] == 2
    assert diagnostics["presented_fps"] > 0.0
    assert diagnostics["duplicate_frames"] == 1
    assert diagnostics["skipped_frames"] == 1
    assert diagnostics["brightness_samples"] == 1
    assert diagnostics["avg_capture_frame_interval_ms"] > 0.0
    assert diagnostics["avg_compositor_tick_ms"] > 0.0
    assert diagnostics["avg_warp_to_drawable_ms"] > 0.0
    assert diagnostics["avg_brightness_sample_ms"] > 0.0
    assert diagnostics["drawable_copy_frames"] == 2
    assert diagnostics["drawable_copy_pixels"] == 10_000
    assert diagnostics["mip_generation_frames"] == 2
    assert diagnostics["mip_generation_source_pixels"] == 10_000
    assert diagnostics["warp_dispatch_pixels"] == 462


def test_fullscreen_compositor_keeps_residency_diagnostics_when_pipeline_snapshot_fails(monkeypatch):
    import spoke.fullscreen_compositor as fullscreen_compositor

    from spoke.fullscreen_compositor import FullScreenCompositor

    class Pipeline:
        def diagnostics_snapshot(self):
            raise RuntimeError("diagnostics unavailable")

    monkeypatch.setattr(fullscreen_compositor.logger, "debug", lambda *args, **kwargs: None)

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._lock = threading.Lock()
    compositor._presented_count = 2
    compositor._pipeline = Pipeline()

    diagnostics = compositor.diagnostics_snapshot()

    assert diagnostics["presented_frames"] == 2
    assert diagnostics["capture_frames"] == 0
    assert "mip_generation_frames" not in diagnostics


def test_submission_metrics_cannot_impersonate_displayed_frames():
    from spoke.fullscreen_compositor import FullScreenCompositor

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._lock = threading.Lock()
    compositor._presented_count = 3
    compositor._pipeline = None
    diagnostics = compositor.diagnostics_snapshot()
    assert diagnostics["presentation_counter_authority"] == "submission_only"
    assert diagnostics["submitted_frames"] == 3
    assert diagnostics["displayed_frames"] == 0
    assert diagnostics["avg_source_age_ms"] is None


def test_fullscreen_capture_accepts_shareable_content_after_five_seconds(monkeypatch):
    import spoke.fullscreen_compositor as fullscreen_compositor

    from spoke.fullscreen_compositor import FullScreenCompositor, _CaptureStartAttempt

    content = object()

    class SimulatedEvent:
        def __init__(self):
            self.elapsed = 0.0
            self.signaled = False

        def set(self):
            self.signaled = True

        def wait(self, timeout=None):
            self.elapsed += 5.1 if timeout is None else timeout
            if self.elapsed > 5.0 and not self.signaled:
                ShareableContent.completion(content, None)
            return self.signaled

    class ShareableContent:
        completion = None

        @classmethod
        def getShareableContentWithCompletionHandler_(cls, completion):
            cls.completion = completion

    class DisplayLookupReached(Exception):
        pass

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._capture_start_lock = threading.RLock()
    attempt = _CaptureStartAttempt(generation=1)
    compositor._capture_attempt = attempt

    def match_display(actual_content):
        assert actual_content is content
        raise DisplayLookupReached

    compositor._match_display = match_display
    monkeypatch.setattr(fullscreen_compositor, "threading", SimpleNamespace(Event=SimulatedEvent))
    monkeypatch.setattr(
        fullscreen_compositor,
        "_load_screencapturekit_bridge",
        lambda: {"SCShareableContent": ShareableContent},
    )

    with pytest.raises(DisplayLookupReached):
        compositor._start_capture(attempt)


def test_fullscreen_capture_preserves_shareable_content_callback_error():
    import inspect

    from spoke.fullscreen_compositor import FullScreenCompositor

    class NSError:
        def __str__(self):
            return "SCK denied display enumeration"

    class ShareableContent:
        @staticmethod
        def getShareableContentWithCompletionHandler_(completion):
            positional = [
                parameter
                for parameter in inspect.signature(completion).parameters.values()
                if parameter.kind
                in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
            ]
            if len(positional) != 1:
                raise TypeError(
                    "observed PyObjC ScreenCaptureKit block requires one argument"
                )
            completion(None, NSError())

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)

    with pytest.raises(RuntimeError, match="SCK denied display enumeration"):
        compositor._fetch_shareable_content(
            {"SCShareableContent": ShareableContent},
            should_continue=lambda: True,
        )


def test_fullscreen_capture_classifies_empty_shareable_content_as_retryable():
    import importlib

    compositor_module = importlib.import_module("spoke.fullscreen_compositor")
    from spoke.fullscreen_compositor import FullScreenCompositor

    class ShareableContent:
        @staticmethod
        def getShareableContentWithCompletionHandler_(completion):
            completion(None)

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)

    with pytest.raises(
        compositor_module._ShareableContentUnavailableError,
        match="without content or error",
    ):
        compositor._fetch_shareable_content(
            {"SCShareableContent": ShareableContent},
            should_continue=lambda: True,
        )


def test_fullscreen_capture_cancels_pending_shareable_content_wait(monkeypatch):
    import spoke.fullscreen_compositor as fullscreen_compositor

    from spoke.fullscreen_compositor import FullScreenCompositor, _CaptureStartAttempt

    real_event = threading.Event
    callback_registered = real_event()
    release_callback = {}

    class WaitableEvent:
        def __init__(self):
            self.event = real_event()

        def set(self):
            self.event.set()

        def wait(self, timeout=None):
            return self.event.wait(timeout)

    class ShareableContent:
        @classmethod
        def getShareableContentWithCompletionHandler_(cls, completion):
            release_callback["completion"] = completion
            callback_registered.set()

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._capture_start_lock = threading.RLock()
    attempt = _CaptureStartAttempt(generation=1)
    compositor._capture_attempt = attempt
    monkeypatch.setattr(fullscreen_compositor, "threading", SimpleNamespace(Event=WaitableEvent))
    monkeypatch.setattr(
        fullscreen_compositor,
        "_load_screencapturekit_bridge",
        lambda: {"SCShareableContent": ShareableContent},
    )

    worker = threading.Thread(target=compositor._run_capture_start, args=(attempt,), daemon=True)
    worker.start()
    try:
        assert callback_registered.wait(timeout=1.0)
        with compositor._capture_start_lock:
            attempt.state = "cancelled"
            attempt.event.set()
        worker.join(timeout=1.0)
        assert not worker.is_alive(), "cancelled capture remained blocked on ScreenCaptureKit"
        assert compositor.capture_start_state == "cancelled"
        assert compositor.capture_start_error is None
    finally:
        if worker.is_alive():
            release_callback["completion"](object(), None)
            worker.join(timeout=1.0)


class _DeferredFilterStream:
    def __init__(self):
        self.calls = []
        self.call_threads = []
        self._condition = threading.Condition()

    def updateContentFilter_completionHandler_(self, content_filter, completion):
        with self._condition:
            self.calls.append((content_filter, completion))
            self.call_threads.append(threading.current_thread())
            self._condition.notify_all()

    def wait_for_calls(self, count):
        with self._condition:
            return self._condition.wait_for(lambda: len(self.calls) >= count, timeout=1.0)

    def complete(self, index, error=None):
        with self._condition:
            completion = self.calls[index][1]
        completion(error)


def _filter_refresh_compositor(monkeypatch, stream):
    import spoke.fullscreen_compositor as compositor_module
    from spoke.fullscreen_compositor import FullScreenCompositor

    class Window:
        def __init__(self, window_id):
            self._window_id = window_id

        def windowID(self):
            return self._window_id

    class Filter:
        @classmethod
        def alloc(cls):
            return cls()

        def initWithDisplay_excludingWindows_(self, display, excluded):
            self.excluded_ids = frozenset(int(window.windowID()) for window in excluded)
            return self

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._capture_start_lock = threading.RLock()
    compositor._capture_filter_refresh_generation = 0
    compositor._capture_filter_refresh_requested = threading.Event()
    compositor._capture_filter_refresh_thread = None
    compositor._capture_filter_applied_generation = 0
    compositor._capture_filter_applied_signature = frozenset()
    compositor._capture_filter_applied_stream = stream
    compositor._capture_filter_update_in_flight = None
    compositor._capture_filter_update_token = 0
    compositor._capture_filter_retry_timer = None
    compositor._capture_filter_retry_token = 0
    compositor._capture_filter_retry_delay = 0.05
    compositor._extra_excluded_ids = set()
    compositor._stream = stream
    compositor._fetch_shareable_content = lambda bridge, **kwargs: object()
    compositor._match_display = lambda content: object()
    compositor._excluded_windows = lambda content, *, extra_excluded_ids=None: list(
        Window(value)
        for value in (
            compositor._extra_excluded_ids
            if extra_excluded_ids is None
            else extra_excluded_ids
        )
    )
    monkeypatch.setattr(
        compositor_module,
        "_load_screencapturekit_bridge",
        lambda: {"SCContentFilter": Filter},
    )
    return compositor


def test_fullscreen_capture_skips_filter_refresh_when_excluded_ids_are_unchanged(monkeypatch):
    from spoke.fullscreen_compositor import FullScreenCompositor

    stream = _DeferredFilterStream()
    compositor = _filter_refresh_compositor(monkeypatch, stream)
    compositor._extra_excluded_ids = {41}
    compositor._capture_filter_applied_signature = frozenset({41})

    compositor.set_excluded_window_ids([41])

    assert compositor._capture_filter_refresh_generation == 0
    assert stream.calls == []


def test_fullscreen_capture_refreshes_changed_filter_off_caller_thread():
    from spoke.fullscreen_compositor import FullScreenCompositor

    compositor = FullScreenCompositor.__new__(FullScreenCompositor)
    compositor._capture_start_lock = threading.RLock()
    compositor._capture_filter_refresh_generation = 0
    compositor._capture_filter_refresh_requested = threading.Event()
    compositor._capture_filter_refresh_thread = None
    compositor._extra_excluded_ids = {41}
    compositor._capture_filter_applied_stream = None
    compositor._capture_filter_applied_signature = None
    compositor._capture_filter_applied_generation = 0
    compositor._capture_filter_update_in_flight = None
    compositor._capture_filter_update_token = 0
    compositor._capture_filter_retry_timer = None
    compositor._capture_filter_retry_token = 0
    compositor._capture_filter_retry_delay = 0.01
    stream = object()
    compositor._stream = stream
    caller_thread = threading.current_thread()
    refresh_finished = threading.Event()
    refresh_calls = []

    def refresh(*args):
        refresh_calls.append((threading.current_thread(), args))
        refresh_finished.set()

    compositor._refresh_capture_filter = refresh
    compositor.set_excluded_window_ids([42])

    try:
        assert refresh_finished.wait(timeout=1.0)
        assert refresh_calls[0][0] is not caller_thread
        assert refresh_calls[0][1] == (stream, 1)
    finally:
        worker = compositor._capture_filter_refresh_thread
        if worker is not None:
            worker.join(timeout=1.0)


def test_fullscreen_capture_new_filter_supersedes_failed_retry(monkeypatch):
    from spoke.fullscreen_compositor import FullScreenCompositor

    stream = _DeferredFilterStream()
    compositor = _filter_refresh_compositor(monkeypatch, stream)

    compositor.set_excluded_window_ids([42])
    assert stream.wait_for_calls(1)
    stream.complete(0, RuntimeError("temporary filter failure"))

    compositor.set_excluded_window_ids([43])
    assert stream.wait_for_calls(2)
    assert stream.calls[1][0].excluded_ids == frozenset({43})
    stream.complete(1)

    assert compositor._capture_filter_applied_signature == frozenset({43})
    assert compositor._capture_filter_applied_stream is stream


def test_fullscreen_capture_retries_latest_filter_error_without_republication(monkeypatch):
    from spoke.fullscreen_compositor import FullScreenCompositor

    stream = _DeferredFilterStream()
    compositor = _filter_refresh_compositor(monkeypatch, stream)

    compositor.set_excluded_window_ids([42])
    assert stream.wait_for_calls(1)
    stream.complete(0, RuntimeError("temporary filter failure"))

    assert stream.wait_for_calls(2), "latest failed filter was stranded without a retry"
    assert stream.calls[1][0].excluded_ids == frozenset({42})
    stream.complete(1)

    assert compositor._capture_filter_applied_signature == frozenset({42})
    assert compositor._capture_filter_applied_stream is stream


def test_same_filter_publication_during_pre_submit_worker_is_not_lost(monkeypatch):
    from spoke.fullscreen_compositor import FullScreenCompositor

    stream = _DeferredFilterStream()
    compositor = _filter_refresh_compositor(monkeypatch, stream)
    first_started = threading.Event()
    release_first = threading.Event()
    retry_started = threading.Event()
    calls = []

    def refresh(current_stream, generation):
        calls.append((current_stream, generation))
        if len(calls) == 1:
            first_started.set()
            release_first.wait(timeout=1.0)
            raise RuntimeError("shareable-content request failed before update submission")
        compositor._capture_filter_applied_stream = current_stream
        compositor._capture_filter_applied_signature = frozenset({42})
        compositor._capture_filter_applied_generation = generation
        retry_started.set()

    compositor._refresh_capture_filter = refresh
    compositor.set_excluded_window_ids([42])
    assert first_started.wait(timeout=1.0)

    compositor.set_excluded_window_ids([42])
    release_first.set()

    try:
        assert retry_started.wait(timeout=1.0), "same-set retry intent was discarded"
        assert calls == [(stream, 1), (stream, 1)]
    finally:
        release_first.set()
        worker = compositor._capture_filter_refresh_thread
        if worker is not None:
            worker.join(timeout=1.0)


def test_fullscreen_capture_serializes_filter_updates_and_applies_latest(monkeypatch):
    stream = _DeferredFilterStream()
    compositor = _filter_refresh_compositor(monkeypatch, stream)

    compositor.set_excluded_window_ids([42])
    assert stream.wait_for_calls(1)
    compositor.set_excluded_window_ids([43])
    time.sleep(0.05)
    assert len(stream.calls) == 1

    stream.complete(0)
    assert stream.wait_for_calls(2)
    assert stream.calls[1][0].excluded_ids == frozenset({43})
    assert len(stream.calls) == 2
    stream.complete(1)

    assert compositor._capture_filter_applied_signature == frozenset({43})
    assert compositor._capture_filter_applied_generation == 2


def test_fullscreen_capture_marks_replaced_stream_filter_errors_stale(monkeypatch, caplog):
    from spoke.fullscreen_compositor import FullScreenCompositor

    caplog.set_level("INFO", logger="spoke.fullscreen_compositor")
    stream = _DeferredFilterStream()
    compositor = _filter_refresh_compositor(monkeypatch, stream)
    replacement = _DeferredFilterStream()

    compositor.set_excluded_window_ids([42])
    assert stream.wait_for_calls(1)
    with compositor._capture_start_lock:
        compositor._stream = replacement
        compositor._capture_filter_applied_stream = replacement
        compositor._capture_filter_applied_signature = frozenset()
        compositor._capture_filter_applied_generation = 0

    stream.complete(0, RuntimeError("late old-stream failure"))

    assert "stale" in caplog.text.lower()
    assert compositor._capture_filter_applied_stream is replacement
    assert compositor._capture_filter_applied_signature == frozenset()
    assert replacement.calls == []
