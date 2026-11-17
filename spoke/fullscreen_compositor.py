"""Full-screen compositor for optical shell warp.

Captures the entire display via ScreenCaptureKit, applies the capsule
warp at the overlay's screen position, and presents the full frame
via a borderless full-screen CAMetalLayer window.  Every pixel on
screen is ours — no seam between warped and unwarped content because
there is no unwarped content visible.

The structural lag (1-2 frames at display refresh rate) is uniform
across the entire display, which reads as "slightly delayed" rather
than "torn overlay."
"""

from __future__ import annotations

import ctypes
from contextlib import nullcontext
import logging
import os
import struct
import threading
import time
import warnings
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import objc
from .command_overlay_trace import enqueue_command_overlay_trace

logger = logging.getLogger(__name__)

if hasattr(objc, "ObjCPointerWarning"):
    warnings.filterwarnings("ignore", category=objc.ObjCPointerWarning)

_shared_overlay_hosts: dict[tuple[str, int], "_SharedOverlayHost"] = {}
_SCK_TARGET_FPS = max(1, int(float(os.environ.get("SPOKE_FULLSCREEN_COMPOSITOR_FPS", "30"))))
_SCK_FRAME_INTERVAL = (1, _SCK_TARGET_FPS, 0, 0)
_SCK_START_RETRY_BASE_SECONDS = 0.25
_SCK_START_RETRY_MAX_SECONDS = 30.0
_FILTER_RETRY_BASE_SECONDS = 0.25
_FILTER_RETRY_MAX_SECONDS = 30.0


@dataclass(frozen=True)
class OverlayClientIdentity:
    client_id: str
    display_id: int | str
    role: str


@dataclass
class _CaptureStartAttempt:
    generation: int
    on_state: Any = None
    state: str = "pending"
    error: BaseException | None = None
    stream: Any = None
    event: threading.Event = field(default_factory=threading.Event)


class _ShareableContentUnavailableError(RuntimeError):
    """ScreenCaptureKit completed without content or a reported error."""


@dataclass(frozen=True)
class OpticalShellGeometrySnapshot:
    center_x: float
    center_y: float
    content_width_points: float
    content_height_points: float
    corner_radius_points: float
    cut_radius_points: float
    band_width_points: float
    tail_width_points: float


@dataclass(frozen=True)
class OpticalShellMaterialSnapshot:
    initial_brightness: float
    min_brightness: float = 0.0
    gpu_material_enabled: float = 0.0
    gpu_material_brightness: float = 0.5
    gpu_material_opacity: float = 1.0
    gpu_material_feather_points: float = 0.0
    gpu_material_fill_overscan_points: float = 0.0
    gpu_material_base_width_points: float = 0.0
    gpu_material_base_height_points: float = 0.0
    gpu_material_base_corner_radius_points: float = 0.0
    gpu_material_height_frac: float = 1.0
    gpu_material_text_contrast_bias: float = 0.5
    gpu_material_ridge_emphasis: float = 0.5
    core_magnification: float = 1.0
    ring_amplitude_points: float = 0.0
    tail_amplitude_points: float = 0.0
    mip_blur_strength: float = 1.0
    warp_mode: float = 0.0
    scar_amount: float = 0.0
    scar_seam_length_frac: float = 0.70
    scar_seam_thickness_frac: float = 0.15
    scar_seam_focus_frac: float = 0.34
    scar_vertical_grip: float = 0.20
    scar_horizontal_grip: float = 0.07
    scar_axis_rotation: float = 0.0
    scar_mirrored_lip: float = 0.0
    bleed_zone_frac: float | None = None
    exterior_mix_width_points: float | None = None
    x_squeeze: float | None = None
    y_squeeze: float | None = None
    cleanup_blur_radius_points: float = 0.0
    debug_visualize: bool = False
    debug_grid_spacing_points: float = 18.0


@dataclass(frozen=True)
class OverlayRenderSnapshot:
    identity: OverlayClientIdentity
    generation: int
    visible: bool
    geometry: OpticalShellGeometrySnapshot
    material: OpticalShellMaterialSnapshot
    excluded_window_ids: tuple[int, ...] = ()
    z_index: int = 0
    presentation_layer: str | None = None
    presentation_order: int = 0
    visibility_scope: str = "independent"
    presentation_generation: int | None = None
    presentation_requested_state: str | None = None
    presentation_publisher_state: str | None = None
    include_carrier_window_in_capture: bool = False
    clip_captured_carrier_to_shell: bool = False
    optical_field: Mapping[str, Any] | None = None


def _load_screencapturekit_bridge():
    from spoke.backdrop_stream import _load_screencapturekit_bridge as load_bridge

    return load_bridge()


def _make_stream_handler_queue(name: str):
    from spoke.backdrop_stream import _make_stream_handler_queue as make_queue

    return make_queue(name)


def _build_stream_output_class():
    from spoke.backdrop_stream import _build_stream_output_class as build_stream_output_class

    return build_stream_output_class()


def _screen_registry_key(screen) -> tuple[str, int]:
    try:
        from spoke.backdrop_stream import _screen_display_id

        display_id = _screen_display_id(screen)
        if display_id is not None:
            return ("display", int(display_id))
    except Exception:
        pass
    return ("object", id(screen))


def _normalize_shell_configs(shell_configs) -> list[dict]:
    if shell_configs is None:
        return []
    if isinstance(shell_configs, dict):
        return [dict(shell_configs)]
    configs = []
    for config in shell_configs:
        if config:
            configs.append(dict(config))
    return configs


def _wants_continuous_present(shell_configs: list[dict]) -> bool:
    return any(bool(config.get("continuous_present")) for config in shell_configs)


def _initial_brightness_from_shell_config(config: dict | None, fallback: float) -> float:
    if config is None:
        return fallback
    try:
        value = float(config.get("initial_brightness", fallback))
    except (TypeError, ValueError):
        return fallback
    return max(0.0, min(1.0, value))


def _configure_stream_frame_interval(config) -> None:
    if hasattr(config, "setMinimumFrameInterval_"):
        config.setMinimumFrameInterval_(_SCK_FRAME_INTERVAL)


def _average_ms(total_ms: float, count: int) -> float:
    if count <= 0:
        return 0.0
    return total_ms / count


def _clamp_sample_bounds(start: float, extent: float, limit: int) -> tuple[int, int] | None:
    lo = max(int(start), 0)
    hi = min(int(start + extent), int(limit))
    if hi <= lo:
        return None
    return lo, hi


def _sample_pixel_buffer_brightness(
    pixel_buffer,
    width: int,
    height: int,
    config: dict,
    screen,
) -> float | None:
    """Sample shell-region luminance from the live SCK pixel buffer."""
    if pixel_buffer is None or width <= 0 or height <= 0:
        return None
    bridge = _load_screencapturekit_bridge()
    if bridge is None:
        return None
    cv_lib = bridge.get("_cv_lib")
    if cv_lib is None:
        return None

    raw_pb = objc.pyobjc_id(pixel_buffer)
    readonly = 1
    try:
        cv_lib.CVPixelBufferLockBaseAddress.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        cv_lib.CVPixelBufferLockBaseAddress.restype = ctypes.c_int
        cv_lib.CVPixelBufferUnlockBaseAddress.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        cv_lib.CVPixelBufferUnlockBaseAddress.restype = ctypes.c_int
        cv_lib.CVPixelBufferGetBaseAddress.argtypes = [ctypes.c_void_p]
        cv_lib.CVPixelBufferGetBaseAddress.restype = ctypes.c_void_p
        cv_lib.CVPixelBufferGetBytesPerRow.argtypes = [ctypes.c_void_p]
        cv_lib.CVPixelBufferGetBytesPerRow.restype = ctypes.c_size_t
        cv_lib.CVPixelBufferGetWidth.argtypes = [ctypes.c_void_p]
        cv_lib.CVPixelBufferGetWidth.restype = ctypes.c_size_t
        cv_lib.CVPixelBufferGetHeight.argtypes = [ctypes.c_void_p]
        cv_lib.CVPixelBufferGetHeight.restype = ctypes.c_size_t
    except Exception:
        return None

    try:
        if cv_lib.CVPixelBufferLockBaseAddress(raw_pb, readonly) != 0:
            return None
    except Exception:
        return None

    try:
        base = cv_lib.CVPixelBufferGetBaseAddress(raw_pb)
        bytes_per_row = int(cv_lib.CVPixelBufferGetBytesPerRow(raw_pb))
        buffer_width = int(cv_lib.CVPixelBufferGetWidth(raw_pb) or width)
        buffer_height = int(cv_lib.CVPixelBufferGetHeight(raw_pb) or height)
        if not base or bytes_per_row <= 0 or buffer_width <= 0 or buffer_height <= 0:
            return None

        cx = float(config.get("center_x", buffer_width * 0.5))
        cy = float(config.get("center_y", buffer_height * 0.5))
        rw = float(config.get("content_width_points", buffer_width)) * 0.5
        rh = float(config.get("content_height_points", buffer_height)) * 0.5
        x_bounds = _clamp_sample_bounds(cx - rw, rw * 2.0, buffer_width)
        y_bounds = _clamp_sample_bounds(cy - rh, rh * 2.0, buffer_height)
        if x_bounds is None or y_bounds is None:
            return None

        x0, x1 = x_bounds
        y0, y1 = y_bounds
        data = (ctypes.c_ubyte * (bytes_per_row * buffer_height)).from_address(base)
        total = 0.0
        count = 0
        for sy in range(y0, y1, 5):
            row = sy * bytes_per_row
            for sx in range(x0, x1, 5):
                offset = row + (sx * 4)
                if offset + 2 < len(data):
                    b = data[offset]
                    g = data[offset + 1]
                    r = data[offset + 2]
                    total += (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
                    count += 1
        if count <= 0:
            return None
        return total / count
    except Exception:
        return None
    finally:
        try:
            cv_lib.CVPixelBufferUnlockBaseAddress(raw_pb, readonly)
        except Exception:
            pass


def _fps_from_intervals(count: int, total_interval_ms: float) -> float:
    if count <= 1 or total_interval_ms <= 0:
        return 0.0
    return ((count - 1) * 1000.0) / total_interval_ms


class FullScreenCompositor:
    """Full-display capture → Metal warp → full-screen presentation."""

    # Class-level registry of all active compositor window IDs.
    # Each compositor excludes all registered windows from its capture
    # to prevent feedback loops when multiple compositors run concurrently.
    _active_compositor_windows: set[int] = set()

    def __init__(self, screen, *, capture_rect=None):
        self._screen = screen
        from .compositor_viewport import CaptureViewport
        self._capture_viewport = (
            CaptureViewport.for_screen(screen, capture_rect) if capture_rect is not None else None
        )
        self._lock = threading.Lock()
        self._running = False

        from spoke.metal_warp import get_metal_warp_pipeline
        self._pipeline = get_metal_warp_pipeline()
        if self._pipeline is None:
            raise RuntimeError("Metal warp pipeline unavailable")

        # State
        self._latest_iosurface = None
        self._latest_pixel_buffer = None
        self._latest_width = 0
        self._latest_height = 0
        self._latest_frame_generation = 0
        self._shell_configs: list[dict] = []
        self._config_generation = 0
        self._rendered_frame_generation = 0
        self._rendered_config_generation = 0
        self._window = None
        self._metal_layer = None
        self._display_link = None
        self._presentation_signature = None
        self._presentation_epoch = 0
        self._awaiting_resume_frame = False
        self._resume_frame_pending = False
        self._stream = None
        self._stream_output = None
        self._stream_renderer_proxy = None
        self._stream_handler_queue = None
        self._capture_thread = None
        self._capture_start_lock = threading.RLock()
        self._capture_attempt_generation = 0
        self._capture_attempt: _CaptureStartAttempt | None = None
        self._extra_excluded_ids = set()
        self._capture_filter_refresh_generation = 0
        self._capture_filter_refresh_requested = threading.Event()
        self._capture_filter_refresh_thread = None
        self._capture_filter_applied_generation = 0
        self._capture_filter_applied_signature = None
        self._capture_filter_applied_stream = None
        self._capture_filter_update_in_flight = None
        self._capture_filter_update_token = 0
        self._capture_filter_retry_timer = None
        self._capture_filter_retry_token = 0
        self._capture_filter_retry_delay = _FILTER_RETRY_BASE_SECONDS
        self._capture_content = None
        self._capture_display = None
        self._last_optical_witness_receipts: dict[str, tuple[int, int, int]] = {}

        # First-present callback (called once from render thread on 0->1 transition)
        self._on_first_present = None
        self._present_callbacks: list[tuple[int, object]] = []

        # Diagnostics
        self._frame_count = 0
        self._presented_count = 0
        self._last_report_time = 0.0
        self._interval_frame_count = 0
        self._interval_presented = 0
        self._last_drawable_size = (0, 0)
        self._capture_frame_count = 0
        self._display_link_ticks = 0
        self._duplicate_frames = 0
        self._skipped_frames = 0
        self._brightness_samples = 0
        self._windowserver_brightness_samples = 0
        self._warp_to_drawable_calls = 0
        self._total_capture_frame_interval_ms = 0.0
        self._total_display_link_interval_ms = 0.0
        self._total_presented_interval_ms = 0.0
        self._total_brightness_sample_interval_ms = 0.0
        self._total_compositor_tick_ms = 0.0
        self._total_presented_frame_ms = 0.0
        self._total_warp_to_drawable_ms = 0.0
        self._total_brightness_sample_ms = 0.0
        self._total_windowserver_brightness_sample_ms = 0.0
        self._last_capture_frame_at = None
        self._last_display_link_at = None
        self._last_presented_at = None
        self._last_brightness_sample_at = None

        # Brightness sampling from the captured IOSurface
        self._sampled_brightness = 0.5
        self._brightness_sample_frame = 0
        _BRIGHTNESS_SAMPLE_INTERVAL_FRAMES = 15  # every ~250ms at 60fps

    def start(self, shell_config: dict, *, on_capture_state=None) -> bool:
        """Create the full-screen window and start capture + render loop."""
        if self._running:
            return True
        self._ensure_diagnostics_fields()
        try:
            self._presentation_epoch = getattr(self, "_presentation_epoch", 0) + 1
            self._resume_frame_pending = False
            self._shell_configs = _normalize_shell_configs(shell_config)
            if self._shell_configs:
                self._sampled_brightness = _initial_brightness_from_shell_config(
                    self._shell_configs[0],
                    self._sampled_brightness,
                )
            # Reset temporal accumulation and presented count so the first
            # frame doesn't blend with stale content and readiness checks
            # correctly wait for the new session's first present.
            if self._pipeline is not None:
                self._pipeline.reset_temporal_state()
            self._config_generation += 1
            self._rendered_config_generation = -1
            self._presented_count = 0
            self._presentation_timing.reset()
            self._create_fullscreen_window()
            self._start_display_link()
            self._running = True
            self._start_capture_async(on_capture_state=on_capture_state)
            logger.info("FullScreenCompositor: capture start requested")
            return True
        except Exception:
            logger.info("FullScreenCompositor: failed to request capture", exc_info=True)
            self.stop()
            return False

    def _start_capture_async(self, *, on_capture_state=None) -> None:
        with self._capture_start_lock:
            previous = self._capture_attempt
            previous_stream = None
            if previous is not None and previous.state in {"pending", "started"}:
                previous.state = "cancelled"
                previous.event.set()
                previous_stream = previous.stream
            self._capture_attempt_generation += 1
            attempt = _CaptureStartAttempt(
                generation=self._capture_attempt_generation,
                on_state=on_capture_state,
            )
            self._capture_attempt = attempt
            if previous_stream is not None and self._stream is previous_stream:
                self._clear_stream_refs_locked(previous_stream)
            thread = threading.Thread(
                target=self._run_capture_start,
                args=(attempt,),
                name="SpokeFullScreenCompositorCapture",
                daemon=True,
            )
            self._capture_thread = thread
        if previous_stream is not None:
            self._stop_stream(previous_stream)
        self._publish_capture_state(attempt)
        thread.start()

    def _capture_attempt_is_current(self, attempt) -> bool:
        with self._capture_start_lock:
            return self._capture_attempt is attempt and attempt.state == "pending"

    def _publish_capture_state(self, attempt) -> None:
        with self._capture_start_lock:
            if self._capture_attempt is not attempt:
                return
            callback = attempt.on_state
            state = attempt.state
            error = None if attempt.error is None else str(attempt.error)
        if callable(callback):
            try:
                callback(state, error)
            except Exception:
                logger.info("FullScreenCompositor: capture-state callback failed", exc_info=True)

    def _set_capture_attempt_state(self, attempt, state, error=None, *, publish=True) -> bool:
        with self._capture_start_lock:
            if self._capture_attempt is not attempt or attempt.state != "pending":
                return False
            attempt.state = state
            attempt.error = error
            attempt.event.set()
        if publish:
            self._publish_capture_state(attempt)
        return True

    def _run_capture_start(self, attempt) -> None:
        retry_delay = _SCK_START_RETRY_BASE_SECONDS
        while self._capture_attempt_is_current(attempt):
            try:
                self._start_capture(attempt)
                return
            except _ShareableContentUnavailableError as exc:
                if not self._capture_attempt_is_current(attempt):
                    return
                logger.info(
                    "FullScreenCompositor: shareable content unavailable; retrying in %.2fs: %s",
                    retry_delay,
                    exc,
                )
                if attempt.event.wait(retry_delay):
                    return
                retry_delay = min(retry_delay * 2.0, _SCK_START_RETRY_MAX_SECONDS)
            except Exception as exc:
                if self._set_capture_attempt_state(attempt, "failed", exc, publish=False):
                    logger.info("FullScreenCompositor: capture failed to start", exc_info=True)
                    self._schedule_stop_after_capture_failure(attempt)
                return

    def _schedule_stop_after_capture_failure(self, attempt) -> None:
        try:
            from PyObjCTools import AppHelper

            AppHelper.callAfter(self._finish_capture_failure, attempt)
        except Exception:
            self._finish_capture_failure(attempt)

    def _finish_capture_failure(self, attempt) -> None:
        with self._capture_start_lock:
            if self._capture_attempt is not attempt or attempt.state != "failed":
                return
            stream = attempt.stream
            attempt.stream = None
            if stream is not None and getattr(self, "_stream", None) is stream:
                self._clear_stream_refs_locked(stream)
            self._running = False
        self._stop_display_link()
        self._stop_stream(stream)
        self._destroy_fullscreen_window()
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                self._latest_iosurface = None
                self._latest_pixel_buffer = None
        self._publish_capture_state(attempt)

    def stop(self) -> None:
        """Tear down everything."""
        self._stop_activity(retain_presentation=False)

    def suspend(self) -> None:
        """Stop capture/render activity while retaining hidden presentation objects."""
        self._stop_activity(retain_presentation=True)

    def _stop_activity(self, *, retain_presentation):
        with self._capture_start_lock:
            attempt = self._capture_attempt
            if attempt is not None and attempt.state in {"pending", "started"}:
                attempt.state = "cancelled"
                attempt.event.set()
                notify = True
            else:
                notify = False
            self._running = False
            self._presentation_epoch = getattr(self, "_presentation_epoch", 0) + 1
        if retain_presentation and self._display_link is not None:
            from .metal_warp import _pause_display_link
            _pause_display_link(self._display_link)
        else:
            self._stop_display_link()
        self._stop_capture()
        if retain_presentation and self._window is not None:
            self._window.setAlphaValue_(0.0)
            self._window.orderOut_(None)
        else:
            self._destroy_fullscreen_window()
        with self._lock:
            self._latest_iosurface = None
            self._latest_pixel_buffer = None
            self._latest_width = self._latest_height = 0
            self._on_first_present = None
            self._present_callbacks = []
            self._resume_frame_pending = False
        logger.info(
            "FullScreenCompositor: stopped (%d presented / %d ticks)",
            self._presented_count, self._frame_count,
        )
        if notify:
            self._publish_capture_state(attempt)

    def update_shell_config(self, config: dict) -> None:
        """Update the warp parameters (capsule position, size, etc.)."""
        self.update_shell_configs([config] if config else [])

    def update_shell_configs(self, shell_configs) -> None:
        """Replace the active shell-config set."""
        normalized = _normalize_shell_configs(shell_configs)
        with self._lock:
            if normalized == self._shell_configs:
                return
            self._shell_configs = normalized
            self._config_generation += 1

    def update_shell_config_key(self, key: str, value) -> None:
        """Update a single key in the shell config without replacing."""
        with self._lock:
            if self._shell_configs:
                if self._shell_configs[0].get(key) == value:
                    return
                self._shell_configs[0][key] = value
                self._config_generation += 1

    @property
    def sampled_brightness(self) -> float:
        """Average brightness of the capsule region."""
        return self._sampled_brightness

    @property
    def presented_count(self) -> int:
        """Legacy count of submitted presentations, not observed display events."""
        return self._presented_count

    @property
    def capture_start_state(self) -> str:
        """Truthful state of the current ScreenCaptureKit start attempt."""
        with self._capture_start_lock:
            attempt = self._capture_attempt
            return "idle" if attempt is None else attempt.state

    @property
    def capture_start_error(self) -> str | None:
        with self._capture_start_lock:
            attempt = self._capture_attempt
            error = None if attempt is None else attempt.error
        return None if error is None else str(error)

    @property
    def capture_attempt_generation(self) -> int:
        with self._capture_start_lock:
            return self._capture_attempt_generation

    @property
    def config_generation(self) -> int:
        """Current compositor config generation."""
        return int(getattr(self, "_config_generation", 0))

    @property
    def rendered_config_generation(self) -> int:
        """Most recent config generation that reached a presented frame."""
        return int(getattr(self, "_rendered_config_generation", -1))

    def optical_witness_state(self) -> dict[str, int | str]:
        with self._capture_start_lock:
            attempt = self._capture_attempt
            capture_attempt_generation = int(self._capture_attempt_generation)
            capture_state = "idle" if attempt is None else str(attempt.state)
        with self._lock:
            return {
                "capture_attempt_generation": capture_attempt_generation,
                "capture_state": capture_state,
                "capture_frame_generation": int(self._latest_frame_generation),
                "rendered_frame_generation": int(self._rendered_frame_generation),
                "config_generation": int(self._config_generation),
                "rendered_config_generation": int(self._rendered_config_generation),
                "presented_count": int(self._presented_count),
            }

    def set_on_config_present(self, callback, *, min_config_generation=None) -> None:
        """Invoke callback once a frame containing min_config_generation presents."""
        if callback is None:
            return
        try:
            target_generation = int(
                self._config_generation
                if min_config_generation is None
                else min_config_generation
            )
        except (TypeError, ValueError):
            target_generation = int(self._config_generation)
        should_fire = False
        with self._lock:
            if (
                self._presented_count > 0
                and self._rendered_config_generation >= target_generation
            ):
                should_fire = True
            else:
                self._present_callbacks.append((target_generation, callback))
        if should_fire:
            try:
                callback()
            except Exception:
                pass

    def _ensure_diagnostics_fields(self) -> None:
        if not hasattr(self, "_presentation_timing"):
            from .presentation_timing import PresentationTiming

            self._presentation_timing = PresentationTiming(
                lambda record: enqueue_command_overlay_trace("compositor.drawable.presentation", **record)
            )
        defaults = {
            "_config_generation": 0,
            "_rendered_config_generation": -1,
            "_rendered_frame_generation": 0,
            "_on_first_present": None,
            "_present_callbacks": [],
            "_capture_frame_count": 0,
            "_display_link_ticks": 0,
            "_duplicate_frames": 0,
            "_skipped_frames": 0,
            "_brightness_samples": 0,
            "_windowserver_brightness_samples": 0,
            "_warp_to_drawable_calls": 0,
            "_total_capture_frame_interval_ms": 0.0,
            "_total_display_link_interval_ms": 0.0,
            "_total_presented_interval_ms": 0.0,
            "_total_brightness_sample_interval_ms": 0.0,
            "_total_compositor_tick_ms": 0.0,
            "_total_presented_frame_ms": 0.0,
            "_total_warp_to_drawable_ms": 0.0,
            "_total_brightness_sample_ms": 0.0,
            "_total_windowserver_brightness_sample_ms": 0.0,
            "_last_capture_frame_at": None,
            "_last_display_link_at": None,
            "_last_presented_at": None,
            "_last_brightness_sample_at": None,
        }
        for name, value in defaults.items():
            if not hasattr(self, name):
                setattr(self, name, value)

    def diagnostics_snapshot(self) -> dict[str, float | int]:
        """Return compositor residency counters and cheap timing proxies."""
        self._ensure_diagnostics_fields()
        with self._lock:
            capture_frames = int(self._capture_frame_count)
            display_ticks = int(self._display_link_ticks)
            presented_frames = int(self._presented_count)
            brightness_samples = int(self._brightness_samples)
            windowserver_brightness_samples = int(self._windowserver_brightness_samples)
            warp_calls = int(self._warp_to_drawable_calls)
            capture_interval_ms = float(self._total_capture_frame_interval_ms)
            display_interval_ms = float(self._total_display_link_interval_ms)
            presented_interval_ms = float(self._total_presented_interval_ms)
            brightness_interval_ms = float(self._total_brightness_sample_interval_ms)
            total_compositor_tick_ms = float(self._total_compositor_tick_ms)
            total_presented_frame_ms = float(self._total_presented_frame_ms)
            total_warp_to_drawable_ms = float(self._total_warp_to_drawable_ms)
            total_brightness_sample_ms = float(self._total_brightness_sample_ms)
            total_windowserver_brightness_sample_ms = float(
                self._total_windowserver_brightness_sample_ms
            )
            duplicate_frames = int(self._duplicate_frames)
            skipped_frames = int(self._skipped_frames)
        diagnostics = {
            "presentation_counter_authority": "submission_only",
            "submitted_frames": presented_frames,
            "presentation_timing_enabled": os.environ.get("SPOKE_COMPOSITOR_PRESENTATION_TIMING") == "1",
            "sck_requested_fps": _SCK_TARGET_FPS,
            "capture_frames": capture_frames,
            "capture_fps": _fps_from_intervals(capture_frames, capture_interval_ms),
            "display_link_ticks": display_ticks,
            "display_link_fps": _fps_from_intervals(display_ticks, display_interval_ms),
            "presented_frames": presented_frames,
            "presented_fps": _fps_from_intervals(presented_frames, presented_interval_ms),
            "skipped_frames": skipped_frames,
            "duplicate_frames": duplicate_frames,
            "brightness_samples": brightness_samples,
            "windowserver_brightness_samples": windowserver_brightness_samples,
            "avg_capture_frame_interval_ms": _average_ms(
                capture_interval_ms,
                max(capture_frames - 1, 0),
            ),
            "avg_display_link_interval_ms": _average_ms(
                display_interval_ms,
                max(display_ticks - 1, 0),
            ),
            "avg_presented_interval_ms": _average_ms(
                presented_interval_ms,
                max(presented_frames - 1, 0),
            ),
            "avg_brightness_sample_interval_ms": _average_ms(
                brightness_interval_ms,
                max(brightness_samples - 1, 0),
            ),
            "avg_compositor_tick_ms": _average_ms(
                total_compositor_tick_ms,
                display_ticks,
            ),
            "avg_presented_frame_ms": _average_ms(
                total_presented_frame_ms,
                presented_frames,
            ),
            "avg_warp_to_drawable_ms": _average_ms(
                total_warp_to_drawable_ms,
                warp_calls,
            ),
            "avg_brightness_sample_ms": _average_ms(
                total_brightness_sample_ms,
                brightness_samples,
            ),
            "avg_windowserver_brightness_sample_ms": _average_ms(
                total_windowserver_brightness_sample_ms,
                windowserver_brightness_samples,
            ),
        }
        pipeline = getattr(self, "_pipeline", None)
        diagnostics.update(self._presentation_timing.snapshot())
        pipeline_diagnostics = getattr(pipeline, "diagnostics_snapshot", None)
        if callable(pipeline_diagnostics):
            try:
                diagnostics.update(dict(pipeline_diagnostics()))
            except Exception:
                logger.debug("Metal pipeline diagnostics snapshot failed", exc_info=True)
        return diagnostics

    def refresh_brightness(self) -> None:
        """Re-sample capsule region brightness.  Call from main thread."""
        with self._lock:
            configs = list(self._shell_configs)
            iosurface = self._latest_iosurface
            pixel_buffer = self._latest_pixel_buffer
            w = self._latest_width
            h = self._latest_height
        if not configs or w <= 0 or h <= 0:
            return
        self._sample_brightness_with_diagnostics(
            iosurface,
            w,
            h,
            configs[0],
            pixel_buffer,
        )

    def sample_brightness_for_config(self, config: dict) -> float:
        """Sample brightness for a specific shell config."""
        with self._lock:
            iosurface = self._latest_iosurface
            pixel_buffer = self._latest_pixel_buffer
            w = self._latest_width
            h = self._latest_height
        if config is None or w <= 0 or h <= 0:
            return self._sampled_brightness
        self._sample_brightness_with_diagnostics(
            iosurface,
            w,
            h,
            config,
            pixel_buffer,
        )
        return self._sampled_brightness

    def _sample_brightness_with_diagnostics(
        self,
        iosurface,
        w,
        h,
        config,
        pixel_buffer=None,
    ) -> None:
        self._ensure_diagnostics_fields()
        sample_start = time.monotonic()
        source = None
        try:
            source = self._sample_iosurface_brightness(iosurface, w, h, config, pixel_buffer)
        finally:
            sample_end = time.monotonic()
            elapsed_ms = max((sample_end - sample_start) * 1000.0, 0.0)
            with self._lock:
                self._brightness_samples += 1
                self._total_brightness_sample_ms += elapsed_ms
                if source == "windowserver":
                    self._windowserver_brightness_samples += 1
                    self._total_windowserver_brightness_sample_ms += elapsed_ms
                if self._last_brightness_sample_at is not None:
                    self._total_brightness_sample_interval_ms += max(
                        (sample_end - self._last_brightness_sample_at) * 1000.0,
                        0.0,
                    )
                self._last_brightness_sample_at = sample_end

    def _sample_iosurface_brightness(self, iosurface, w, h, config, pixel_buffer=None):
        """Sample average luminance of the capsule region.

        Prefer the live SCK pixel buffer already feeding the Metal warp.
        Fall back to a WindowServer rect capture only when the frame buffer
        cannot be read.
        """
        viewport = getattr(self, "_capture_viewport", None)
        local_config = viewport.local_config(config) if viewport is not None else config
        sampled = _sample_pixel_buffer_brightness(pixel_buffer, w, h, local_config, self._screen)
        if sampled is not None:
            self._sampled_brightness = sampled
            return "pixel_buffer"

        try:
            from Quartz import (
                CGWindowListCreateImage,
                kCGWindowListOptionOnScreenBelowWindow,
                CGImageGetWidth, CGImageGetHeight,
                CGImageGetDataProvider, CGDataProviderCopyData,
            )

            # Capsule center in points (config has pixel coords, convert back)
            scale = self._screen.backingScaleFactor() if hasattr(self._screen, 'backingScaleFactor') else 2.0
            cx_pts = config.get("center_x", w * 0.5) / scale
            cy_pts = config.get("center_y", h * 0.5) / scale
            rw_pts = config.get("content_width_points", w) / scale * 0.5
            rh_pts = config.get("content_height_points", h) / scale * 0.5

            # Screen origin (Quartz coords: top-left origin)
            screen_frame = self._screen.frame()
            sox = screen_frame.origin.x
            soy = screen_frame.origin.y
            sh = screen_frame.size.height

            # Convert Cocoa Y (bottom-up) to Quartz Y (top-down)
            # cy_pts is already in Metal coords (top-down from _start_fullscreen_compositor)
            capture_x = sox + cx_pts - rw_pts
            capture_y = soy + cy_pts - rh_pts
            capture_w = rw_pts * 2
            capture_h = rh_pts * 2

            if capture_w <= 0 or capture_h <= 0:
                return

            # Capture below the compositor window (excludes spoke overlay + compositor)
            wid = int(self._window.windowNumber()) if self._window is not None else 0
            rect = ((capture_x, capture_y), (capture_w, capture_h))
            image = CGWindowListCreateImage(
                rect,
                kCGWindowListOptionOnScreenBelowWindow,
                wid,
                0,
            )
            if image is None:
                return

            iw = CGImageGetWidth(image)
            ih = CGImageGetHeight(image)
            data = CGDataProviderCopyData(CGImageGetDataProvider(image))
            if data is None or len(data) == 0 or iw * ih == 0:
                return

            bpp = len(data) // (iw * ih)
            total = 0.0
            count = 0
            step = max(5, 1)
            for sy in range(0, ih, step):
                for sx in range(0, iw, step):
                    offset = (sy * iw + sx) * bpp
                    if offset + 3 <= len(data):
                        r, g, b = data[offset], data[offset + 1], data[offset + 2]
                        lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
                        total += lum
                        count += 1
            if count > 0:
                self._sampled_brightness = total / count
            return "windowserver"
        except Exception:
            pass  # non-critical — keep previous brightness
        return None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def window(self):
        """The full-screen NSWindow, for excluding from capture and layering UI."""
        return self._window

    # ------------------------------------------------------------------
    # Full-screen window
    # ------------------------------------------------------------------

    def _create_fullscreen_window(self):
        from AppKit import (
            NSWindow, NSScreen, NSColor,
            NSWindowCollectionBehaviorCanJoinAllSpaces,
            NSWindowCollectionBehaviorStationary,
            NSWindowCollectionBehaviorFullScreenAuxiliary,
            NSBackingStoreBuffered,
            NSView,
        )

        screen = self._screen
        frame = screen.frame()
        viewport = getattr(self, "_capture_viewport", None)
        if viewport is not None:
            from Foundation import NSMakeRect
            origin, size = viewport.window_rect
            frame = NSMakeRect(*origin, *size)
        scale = screen.backingScaleFactor() if hasattr(screen, "backingScaleFactor") else 2.0
        color_space = screen.colorSpace() if hasattr(screen, "colorSpace") else None
        signature = (float(frame.origin.x), float(frame.origin.y),
                     float(frame.size.width), float(frame.size.height), float(scale), color_space)
        if (getattr(self, "_window", None) is not None
                and getattr(self, "_metal_layer", None) is not None
                and signature == getattr(self, "_presentation_signature", None)):
            self._awaiting_resume_frame = True
            self._window.setAlphaValue_(0.0)
            self._window.orderFrontRegardless()
            return
        if getattr(self, "_window", None) is not None:
            self._stop_display_link()
            self._destroy_fullscreen_window()
        self._awaiting_resume_frame = False

        # Borderless, transparent, full-screen, just below the command overlay
        # so the overlay UI (text, fill) renders on top of the warped screen.
        self._window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            frame, 0, NSBackingStoreBuffered, False,
        )
        # Command overlay is at level 26 (_OVERLAY_WINDOW_LEVEL + 1),
        # glow is at 25.  Compositor sits at 24 — above normal windows
        # but below both, so brightness sampling with
        # kCGWindowListOptionOnScreenBelowWindow from the glow window
        # captures the warped content (what the user sees through the fill).
        self._window.setLevel_(24)
        self._window.setOpaque_(False)
        self._window.setBackgroundColor_(NSColor.clearColor())
        self._window.setIgnoresMouseEvents_(True)
        self._window.setHasShadow_(False)
        self._window.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorStationary
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )

        # Content view with CAMetalLayer
        content = NSView.alloc().initWithFrame_(((0, 0), (frame.size.width, frame.size.height)))
        content.setWantsLayer_(True)

        CAMetalLayer = objc.lookUpClass("CAMetalLayer")
        self._metal_layer = CAMetalLayer.alloc().init()
        self._metal_layer.setDevice_(self._pipeline.device)
        self._metal_layer.setPixelFormat_(80)  # BGRA8Unorm
        # SCK defaults to the display color space. Untagged presentation makes
        # a captured patch visibly differ from the live desktop around it.
        if color_space is not None and color_space.CGColorSpace() is not None:
            self._metal_layer.setColorspace_(color_space.CGColorSpace())
        self._metal_layer.setFramebufferOnly_(False)
        self._metal_layer.setOpaque_(False)
        self._metal_layer.setContentsScale_(scale)
        pixel_w = int(frame.size.width * scale)
        pixel_h = int(frame.size.height * scale)
        self._metal_layer.setDrawableSize_((pixel_w, pixel_h))
        if hasattr(self._metal_layer, "setPresentsWithTransaction_"):
            self._metal_layer.setPresentsWithTransaction_(False)
        if hasattr(self._metal_layer, "setMaximumDrawableCount_"):
            self._metal_layer.setMaximumDrawableCount_(3)
        self._metal_layer.setFrame_(((0, 0), (frame.size.width, frame.size.height)))

        content.layer().addSublayer_(self._metal_layer)
        self._window.setContentView_(content)
        self._presentation_signature = signature
        self._window.setAlphaValue_(1.0)
        self._window.orderFrontRegardless()
        # Register in class-level set so other compositors exclude us
        try:
            wid = int(self._window.windowNumber())
            FullScreenCompositor._active_compositor_windows.add(wid)
        except Exception:
            pass

        logger.info(
            "FullScreenCompositor: window %dx%d (%.0fx%.0f px, scale=%.1f)",
            int(frame.size.width), int(frame.size.height), pixel_w, pixel_h, scale,
        )

    def _destroy_fullscreen_window(self):
        if self._window is not None:
            try:
                wid = int(self._window.windowNumber())
                FullScreenCompositor._active_compositor_windows.discard(wid)
            except Exception:
                pass
            try:
                self._window.orderOut_(None)
            except Exception:
                pass
            self._window = None
        self._metal_layer = None
        self._presentation_signature = None

    # ------------------------------------------------------------------
    # SCK full-display capture
    # ------------------------------------------------------------------

    def _start_capture(self, attempt):
        bridge = _load_screencapturekit_bridge()
        if bridge is None:
            raise RuntimeError("ScreenCaptureKit bridge unavailable")

        content = self._fetch_shareable_content(bridge, attempt)
        if content is None:
            if not self._capture_attempt_is_current(attempt):
                return
            raise _ShareableContentUnavailableError(
                "ScreenCaptureKit returned no shareable content"
            )
        if not self._capture_attempt_is_current(attempt):
            return

        # Find our display
        display = self._match_display(content)
        if display is None:
            raise RuntimeError("No matching display found")
        if not self._capture_attempt_is_current(attempt):
            return

        # Build filter: full display, exclude our compositor window
        SCContentFilter = bridge["SCContentFilter"]
        with self._capture_start_lock:
            initial_excluded_ids = frozenset(self._extra_excluded_ids)
            initial_filter_generation = self._capture_filter_refresh_generation
        excluded = self._excluded_windows(content, extra_excluded_ids=initial_excluded_ids)
        resolved_initial_excluded_ids = self._resolved_extra_exclusion_signature(
            excluded, initial_excluded_ids
        )
        logger.info(
            "FullScreenCompositor: excluding %d windows (IDs: %s, total in snapshot: %d)",
            len(excluded),
            [int(w.windowID()) for w in excluded] if excluded else [],
            len(list(content.windows())) if hasattr(content, "windows") else 0,
        )
        content_filter = SCContentFilter.alloc().initWithDisplay_excludingWindows_(display, excluded)

        # Full display is the default. A fixed viewport is an opt-in experiment.
        SCStreamConfiguration = bridge["SCStreamConfiguration"]
        config = SCStreamConfiguration.alloc().init()
        scale = self._screen.backingScaleFactor() if hasattr(self._screen, "backingScaleFactor") else 2.0
        display_frame = display.frame()
        pixel_w = int(display_frame.size.width * scale)
        pixel_h = int(display_frame.size.height * scale)
        viewport = getattr(self, "_capture_viewport", None)
        if viewport is not None:
            config.setSourceRect_(viewport.source_rect)
            pixel_w, pixel_h = viewport.pixel_size
        config.setWidth_(pixel_w)
        config.setHeight_(pixel_h)
        config.setQueueDepth_(8)
        config.setShowsCursor_(False)  # real cursor is visible; baked-in cursor ghosts
        config.setPixelFormat_(1111970369)  # kCVPixelFormatType_32BGRA
        _configure_stream_frame_interval(config)
        if hasattr(config, "setContentScale_"):
            config.setContentScale_(scale)

        # Create stream
        SCStream = bridge["SCStream"]
        stream = SCStream.alloc().initWithFilter_configuration_delegate_(
            content_filter, config, None,
        )

        # Build output handler
        _build_stream_output_class()
        from spoke.backdrop_stream import _ScreenCaptureKitStreamOutput

        # We need a minimal renderer interface for the stream output
        renderer_proxy = _CompositorRendererProxy(self, bridge, attempt=attempt)
        stream_output = _ScreenCaptureKitStreamOutput.alloc().initWithRenderer_(renderer_proxy)
        stream_handler_queue = _make_stream_handler_queue("ai.spoke.fullscreen-compositor")

        result = stream.addStreamOutput_type_sampleHandlerQueue_error_(
            stream_output,
            bridge["SCStreamOutputTypeScreen"],
            stream_handler_queue,
            None,
        )
        if isinstance(result, tuple):
            success = result[0]
        else:
            success = bool(result)
        if not success:
            raise RuntimeError("addStreamOutput failed")

        with self._capture_start_lock:
            if self._capture_attempt is not attempt or attempt.state != "pending":
                stale = True
            else:
                stale = False
                attempt.stream = stream
                self._capture_content = content
                self._capture_display = display
                self._stream = stream
                self._stream_output = stream_output
                self._stream_renderer_proxy = renderer_proxy
                self._stream_handler_queue = stream_handler_queue
                self._capture_filter_applied_stream = stream
                self._capture_filter_applied_signature = resolved_initial_excluded_ids
                self._capture_filter_applied_generation = initial_filter_generation
                stream.startCaptureWithCompletionHandler_(
                    lambda *args: self._capture_start_completed(
                        attempt, stream, args[0] if args else None, pixel_w, pixel_h,
                    )
                )
        if stale:
            self._stop_stream(stream)
            return
        with self._capture_start_lock:
            if self._stream is stream and frozenset(self._extra_excluded_ids) != initial_excluded_ids:
                self._schedule_capture_filter_refresh_locked()
        logger.info("FullScreenCompositor: SCK capture start requested (%dx%d)", pixel_w, pixel_h)

    def _capture_start_completed(self, attempt, stream, error, pixel_w, pixel_h):
        with self._capture_start_lock:
            current = (
                self._capture_attempt is attempt
                and attempt.state == "pending"
                and self._stream is stream
            )
            if not current and self._stream is stream:
                self._clear_stream_refs_locked(stream)
        if not current:
            self._stop_stream(stream)
            return

        if error is not None:
            if self._set_capture_attempt_state(attempt, "failed", error, publish=False):
                logger.info("FullScreenCompositor: SCK capture start failed: %s", error)
                self._schedule_stop_after_capture_failure(attempt)
            return

        if self._set_capture_attempt_state(attempt, "started"):
            logger.info("FullScreenCompositor: SCK capture started (%dx%d)", pixel_w, pixel_h)

    def _stop_capture(self):
        with self._capture_start_lock:
            stream = self._stream
            if stream is not None:
                self._clear_stream_refs_locked(stream)
            attempt = self._capture_attempt
            if attempt is not None and attempt.stream is stream:
                attempt.stream = None
        self._stop_stream(stream)

    def _clear_stream_refs_locked(self, stream):
        if self._stream is not stream:
            return
        self._cancel_capture_filter_retry_locked(reset_delay=True)
        self._stream = None
        self._capture_filter_applied_stream = None
        self._capture_filter_applied_signature = None
        if (
            self._capture_filter_update_in_flight is not None
            and self._capture_filter_update_in_flight[0] is stream
        ):
            self._capture_filter_update_in_flight = None
        self._capture_filter_refresh_requested.set()
        self._stream_output = None
        self._stream_renderer_proxy = None
        self._stream_handler_queue = None
        self._capture_content = None
        self._capture_display = None

    @staticmethod
    def _stop_stream(stream):
        if stream is not None:
            try:
                stream.stopCaptureWithCompletionHandler_(lambda *args: None)
            except Exception:
                pass

    def _match_display(self, content):
        from spoke.backdrop_stream import _screen_display_id
        displays = list(content.displays()) if hasattr(content, "displays") else []
        if not displays:
            return None
        screen_id = _screen_display_id(self._screen)
        if screen_id is None:
            return displays[0]
        for d in displays:
            try:
                if int(d.displayID()) == screen_id:
                    return d
            except Exception:
                continue
        return displays[0]

    def set_excluded_window_ids(self, window_ids: list[int]) -> None:
        """Additional window IDs to exclude from capture (e.g. the overlay window)."""
        normalized = set(int(x) for x in window_ids)
        with self._capture_start_lock:
            changed = normalized != self._extra_excluded_ids
            if changed:
                self._extra_excluded_ids = normalized
                self._capture_filter_refresh_generation += 1
                self._cancel_capture_filter_retry_locked(reset_delay=True)
            stream = self._stream
            if stream is None:
                return
            desired_signature = frozenset(normalized)
            desired_applied = (
                self._capture_filter_applied_stream is stream
                and desired_signature == self._capture_filter_applied_signature
            )
            inflight = self._capture_filter_update_in_flight
            if inflight is not None and inflight[0] is stream:
                if changed or not desired_applied:
                    self._capture_filter_refresh_requested.set()
                return
            worker = self._capture_filter_refresh_thread
            if worker is not None and worker.is_alive():
                if changed or (not desired_applied and self._capture_filter_retry_timer is None):
                    self._capture_filter_refresh_requested.set()
                return
            if self._capture_filter_retry_timer is not None:
                return
            if desired_applied:
                return
            self._schedule_capture_filter_refresh_locked()

    def _schedule_capture_filter_refresh_locked(self) -> None:
        stream = self._stream
        if stream is None or self._capture_filter_update_in_flight is not None:
            return
        if self._capture_filter_retry_timer is not None:
            return
        if (
            self._capture_filter_applied_stream is stream
            and frozenset(self._extra_excluded_ids) == self._capture_filter_applied_signature
        ):
            self._capture_filter_refresh_requested.clear()
            return
        worker = self._capture_filter_refresh_thread
        if worker is not None and worker.is_alive():
            self._capture_filter_refresh_requested.set()
            return
        self._capture_filter_refresh_requested.clear()
        worker = threading.Thread(
            target=self._run_capture_filter_refreshes,
            name="SpokeFullScreenCompositorFilterRefresh",
            daemon=True,
        )
        self._capture_filter_refresh_thread = worker
        try:
            worker.start()
        except Exception:
            self._capture_filter_refresh_thread = None
            self._capture_filter_refresh_requested.clear()
            logger.info(
                "FullScreenCompositor: could not schedule capture filter refresh",
                exc_info=True,
            )
            self._schedule_capture_filter_retry_locked(
                stream,
                self._capture_filter_refresh_generation,
                frozenset(self._extra_excluded_ids),
            )

    def _cancel_capture_filter_retry_locked(self, *, reset_delay: bool) -> None:
        timer = getattr(self, "_capture_filter_retry_timer", None)
        self._capture_filter_retry_timer = None
        self._capture_filter_retry_token = getattr(self, "_capture_filter_retry_token", 0) + 1
        if timer is not None:
            timer.cancel()
        if reset_delay:
            self._capture_filter_retry_delay = _FILTER_RETRY_BASE_SECONDS

    def _schedule_capture_filter_retry_locked(self, stream, generation, desired_signature) -> None:
        if (
            self._stream is not stream
            or self._capture_filter_refresh_generation != generation
            or frozenset(self._extra_excluded_ids) != desired_signature
            or (
                self._capture_filter_applied_stream is stream
                and self._capture_filter_applied_signature == desired_signature
            )
            or self._capture_filter_retry_timer is not None
        ):
            return

        delay = self._capture_filter_retry_delay
        self._capture_filter_retry_delay = min(delay * 2.0, _FILTER_RETRY_MAX_SECONDS)
        self._capture_filter_retry_token += 1
        token = self._capture_filter_retry_token
        timer = threading.Timer(
            delay,
            self._capture_filter_retry_fired,
            args=(token, stream, generation, desired_signature),
        )
        timer.daemon = True
        self._capture_filter_retry_timer = timer
        try:
            timer.start()
        except Exception:
            self._capture_filter_retry_timer = None
            logger.info("FullScreenCompositor: could not schedule filter retry", exc_info=True)

    def _capture_filter_retry_fired(self, token, stream, generation, desired_signature) -> None:
        with self._capture_start_lock:
            if token != self._capture_filter_retry_token:
                return
            self._capture_filter_retry_timer = None
            if (
                self._stream is not stream
                or self._capture_filter_refresh_generation != generation
                or frozenset(self._extra_excluded_ids) != desired_signature
                or (
                    self._capture_filter_applied_stream is stream
                    and self._capture_filter_applied_signature == desired_signature
                )
            ):
                return
            self._schedule_capture_filter_refresh_locked()

    def _run_capture_filter_refreshes(self) -> None:
        worker = threading.current_thread()
        while True:
            with self._capture_start_lock:
                self._capture_filter_refresh_requested.clear()
                stream = self._stream
                generation = self._capture_filter_refresh_generation
                desired_signature = frozenset(self._extra_excluded_ids)
                if (
                    stream is None
                    or self._capture_filter_update_in_flight is not None
                    or (
                        self._capture_filter_applied_stream is stream
                        and self._capture_filter_applied_signature == desired_signature
                    )
                ):
                    if self._capture_filter_refresh_thread is worker:
                        self._capture_filter_refresh_thread = None
                    return
            if stream is not None:
                try:
                    self._refresh_capture_filter(stream, generation)
                except Exception:
                    logger.debug("Failed to refresh compositor exclusions", exc_info=True)
                    with self._capture_start_lock:
                        desired_signature = frozenset(self._extra_excluded_ids)
                        if (
                            not self._capture_filter_refresh_requested.is_set()
                            and self._stream is stream
                            and self._capture_filter_refresh_generation == generation
                        ):
                            self._schedule_capture_filter_retry_locked(
                                stream, generation, desired_signature
                            )
            with self._capture_start_lock:
                if self._capture_filter_refresh_requested.is_set():
                    continue
                if self._capture_filter_update_in_flight is not None:
                    if self._capture_filter_refresh_thread is worker:
                        self._capture_filter_refresh_thread = None
                    return
                if self._capture_filter_refresh_thread is worker:
                    self._capture_filter_refresh_thread = None
                return

    def _capture_filter_refresh_is_current(self, stream, generation) -> bool:
        with self._capture_start_lock:
            return (
                self._stream is stream
                and self._capture_filter_refresh_generation == generation
                and not self._capture_filter_refresh_requested.is_set()
                and self._capture_filter_update_in_flight is None
            )

    def _excluded_windows(self, content, *, extra_excluded_ids=None):
        """Exclude all compositor windows + extra windows from capture."""
        if extra_excluded_ids is None:
            extra_excluded_ids = getattr(self, "_extra_excluded_ids", set())
        exclude_ids = set(extra_excluded_ids)
        # Exclude all active compositor windows (prevents feedback loops)
        exclude_ids.update(FullScreenCompositor._active_compositor_windows)
        if self._window is not None:
            try:
                exclude_ids.add(int(self._window.windowNumber()))
            except Exception:
                pass
        if not exclude_ids:
            return []
        excluded = []
        for w in (list(content.windows()) if hasattr(content, "windows") else []):
            try:
                if int(w.windowID()) in exclude_ids:
                    excluded.append(w)
            except Exception:
                continue
        return excluded

    @staticmethod
    def _resolved_extra_exclusion_signature(excluded_windows, requested_ids):
        resolved = set()
        for window in excluded_windows:
            try:
                window_id = int(window.windowID())
            except Exception:
                continue
            if window_id in requested_ids:
                resolved.add(window_id)
        return frozenset(resolved)

    def _fetch_shareable_content(self, bridge, attempt=None, *, should_continue=None):
        if attempt is None and should_continue is None:
            raise ValueError("shareable-content fetch requires a lifecycle guard")
        SCShareableContent = bridge["SCShareableContent"]

        result = {"content": None, "error": None, "completed": False}
        event = threading.Event()

        def got_content(content, *args):
            error = args[0] if args else None
            result["content"] = content
            result["error"] = error
            result["completed"] = True
            event.set()

        SCShareableContent.getShareableContentWithCompletionHandler_(got_content)
        started_at = time.monotonic()
        pending_logged = False
        while not event.wait(timeout=0.1):
            if attempt is not None and not self._capture_attempt_is_current(attempt):
                return None
            if should_continue is not None and not should_continue():
                return None
            elapsed = time.monotonic() - started_at
            if elapsed >= 5.0 and not pending_logged:
                logger.info(
                    "FullScreenCompositor: ScreenCaptureKit shareable-content request "
                    "still pending after %.1fs",
                    elapsed,
                )
                pending_logged = True

        if result["error"] is not None:
            message = f"ScreenCaptureKit shareable-content request failed: {result['error']}"
            if isinstance(result["error"], BaseException):
                raise RuntimeError(message) from result["error"]
            raise RuntimeError(message)
        if result["completed"] and result["content"] is None:
            raise _ShareableContentUnavailableError(
                "ScreenCaptureKit completed shareable-content request without content or error"
            )
        return result["content"]

    def _refresh_capture_filter(self, stream, generation):
        if not self._capture_filter_refresh_is_current(stream, generation):
            return
        with self._capture_start_lock:
            signature = frozenset(self._extra_excluded_ids)
        bridge = _load_screencapturekit_bridge()
        if bridge is None:
            raise RuntimeError("ScreenCaptureKit bridge unavailable during filter refresh")
        should_continue = lambda: self._capture_filter_refresh_is_current(stream, generation)
        content = self._fetch_shareable_content(bridge, should_continue=should_continue)
        if not should_continue():
            return
        if content is None:
            raise RuntimeError("shareable-content request ended without content")
        display = self._match_display(content)
        if not should_continue():
            return
        if display is None:
            raise RuntimeError("no matching display in shareable content")
        excluded = self._excluded_windows(content, extra_excluded_ids=signature)
        resolved_signature = self._resolved_extra_exclusion_signature(excluded, signature)
        content_filter = bridge["SCContentFilter"].alloc().initWithDisplay_excludingWindows_(
            display,
            excluded,
        )
        if not hasattr(stream, "updateContentFilter_completionHandler_"):
            raise RuntimeError("SCStream does not support content-filter updates")
        with self._capture_start_lock:
            if not self._capture_filter_refresh_is_current(stream, generation):
                return
            self._capture_filter_update_token += 1
            token = self._capture_filter_update_token
            self._capture_filter_update_in_flight = (stream, generation, signature, token)

        def on_updated(error=None, *args):
            self._capture_filter_update_completed(
                stream, generation, signature, resolved_signature, token, error
            )

        try:
            stream.updateContentFilter_completionHandler_(content_filter, on_updated)
        except Exception as exc:
            self._capture_filter_update_completed(
                stream, generation, signature, resolved_signature, token, exc
            )

    def _capture_filter_update_completed(
        self, stream, generation, requested_signature, resolved_signature, token, error
    ):
        with self._capture_start_lock:
            inflight = self._capture_filter_update_in_flight
            owns_update = inflight is not None and inflight[3] == token
            current_stream = self._stream is stream
            current_generation = self._capture_filter_refresh_generation
            desired_signature = frozenset(self._extra_excluded_ids)
            current_request = (
                current_stream
                and generation == current_generation
                and requested_signature == desired_signature
            )
            retry_requested = self._capture_filter_refresh_requested.is_set()
            should_refresh = False
            if owns_update:
                self._capture_filter_update_in_flight = None
                self._capture_filter_refresh_requested.clear()
                if error is None and current_stream:
                    self._capture_filter_applied_stream = stream
                    self._capture_filter_applied_signature = resolved_signature
                    self._capture_filter_applied_generation = generation
                    self._cancel_capture_filter_retry_locked(reset_delay=True)
                desired_unapplied = current_stream and (
                    self._capture_filter_applied_stream is not stream
                    or self._capture_filter_applied_signature != desired_signature
                )
                should_refresh = desired_unapplied and (not current_request or retry_requested)
                if error is not None and current_request and desired_unapplied and not retry_requested:
                    self._schedule_capture_filter_retry_locked(
                        stream, generation, desired_signature
                    )

        stream_label = f"stream={id(stream)} generation={generation}"
        if error is not None:
            if owns_update and current_request:
                logger.info(
                    "FullScreenCompositor: capture filter update failed (%s): %s",
                    stream_label,
                    error,
                )
            else:
                logger.info(
                    "FullScreenCompositor: stale capture filter update failed "
                    "(%s current_generation=%s current_stream=%s): %s",
                    stream_label,
                    current_generation,
                    current_stream,
                    error,
                )
        elif not owns_update or not current_stream:
            logger.debug(
                "FullScreenCompositor: stale capture filter update completed "
                "(%s current_generation=%s current_stream=%s)",
                stream_label,
                current_generation,
                current_stream,
            )

        if should_refresh:
            with self._capture_start_lock:
                self._schedule_capture_filter_refresh_locked()

    def submit_iosurface(self, iosurface, *, width: int, height: int, pixel_buffer=None,
                         source_display_seconds=None, capture_attempt=None):
        """Called from SCK handler queue — must never block.

        If pixel_buffer is provided, we hold a reference to it to prevent
        the SCK buffer pool from recycling the IOSurface before the
        display link thread renders it.
        """
        self._ensure_diagnostics_fields()
        now = time.monotonic()
        with (self._capture_start_lock if capture_attempt is not None else nullcontext()), self._lock:
            if capture_attempt is not None and (
                self._capture_attempt is not capture_attempt
                or capture_attempt.state not in {"pending", "started"} or not self._running
            ):
                return
            self._latest_iosurface = iosurface
            self._latest_pixel_buffer = pixel_buffer  # prevent recycling
            self._latest_width = width
            self._latest_height = height
            self._latest_frame_generation += 1
            self._latest_source_display_seconds = source_display_seconds
            self._capture_frame_count += 1
            if self._last_capture_frame_at is not None:
                self._total_capture_frame_interval_ms += max(
                    (now - self._last_capture_frame_at) * 1000.0,
                    0.0,
                )
            self._last_capture_frame_at = now

    # ------------------------------------------------------------------
    # CVDisplayLink render loop
    # ------------------------------------------------------------------

    def _start_display_link(self):
        from spoke.metal_warp import _create_display_link, _start_display_link
        if self._display_link is None:
            self._display_link = _create_display_link(self._on_display_link)
        if self._display_link is None:
            raise RuntimeError("Failed to create CVDisplayLink")
        _start_display_link(self._display_link)
        self._last_report_time = time.monotonic()

    def _resume_frame_completed(self, epoch, success):
        with self._lock:
            if epoch != self._presentation_epoch or not self._running:
                return
            self._resume_frame_pending = False
            if not success:
                return
            self._awaiting_resume_frame = False
        if self._window is not None:
            self._window.setAlphaValue_(1.0)
            self._window.orderFrontRegardless()

    def _stop_display_link(self):
        dl = self._display_link
        self._display_link = None
        if dl is not None:
            from spoke.metal_warp import _stop_display_link
            try:
                _stop_display_link(dl)
            except Exception:
                pass

    def _on_display_link(self):
        """Called from CVDisplayLink thread at display refresh rate."""
        if not self._running:
            return

        self._ensure_diagnostics_fields()
        tick_start = time.monotonic()
        with self._lock:
            self._display_link_ticks += 1
            if self._last_display_link_at is not None:
                self._total_display_link_interval_ms += max(
                    (tick_start - self._last_display_link_at) * 1000.0,
                    0.0,
                )
            self._last_display_link_at = tick_start
            iosurface = self._latest_iosurface
            w = self._latest_width
            h = self._latest_height
            configs = list(self._shell_configs)
            frame_generation = self._latest_frame_generation
            config_generation = self._config_generation
            source_display_seconds = getattr(self, "_latest_source_display_seconds", None)
            capture_received_seconds = self._last_capture_frame_at
            continuous_present = _wants_continuous_present(configs)
            resume_needed = (getattr(self, "_awaiting_resume_frame", False)
                             and not getattr(self, "_resume_frame_pending", False))

        resume_epoch = None
        try:
            if iosurface is None or w <= 0 or h <= 0 or not configs:
                return
            if (
                frame_generation == self._rendered_frame_generation
                and config_generation == self._rendered_config_generation
                and not continuous_present
                and not resume_needed
            ):
                with self._lock:
                    self._duplicate_frames += 1
                return

            skipped_frames = max(frame_generation - self._rendered_frame_generation - 1, 0)
            if skipped_frames:
                with self._lock:
                    self._skipped_frames += skipped_frames

            self._frame_count += 1
            self._interval_frame_count += 1

            now = time.monotonic()
            elapsed = now - self._last_report_time
            if elapsed >= 5.0:
                fps = self._interval_frame_count / elapsed if elapsed > 0 else 0
                pfps = self._interval_presented / elapsed if elapsed > 0 else 0
                logger.info(
                    "Compositor: %d ticks (%.1f fps), %d presented (%.1f fps)",
                    self._interval_frame_count, fps,
                    self._interval_presented, pfps,
                )
                self._last_report_time = now
                self._interval_frame_count = 0
                self._interval_presented = 0

            if self._metal_layer is None:
                return

            # Validate config before acquiring a drawable — an empty or
            # missing config would default to a full-screen warp that
            # flashes the entire display.
            warp_configs = [dict(config) for config in configs if config]
            if not warp_configs:
                return
            if any("content_width_points" not in config or "center_x" not in config for config in warp_configs):
                return

            viewport = getattr(self, "_capture_viewport", None)
            if viewport is not None:
                if (w, h) != viewport.pixel_size:
                    raise RuntimeError(
                        f"Capture viewport size mismatch: {(w, h)} != {viewport.pixel_size}"
                    )
                warp_configs = [viewport.local_config(config) for config in warp_configs]

            if self._last_drawable_size != (w, h):
                self._metal_layer.setDrawableSize_((w, h))
                self._last_drawable_size = (w, h)
            present_start = time.monotonic()
            drawable = self._metal_layer.nextDrawable()
            if drawable is None:
                return

            if os.environ.get("SPOKE_COMPOSITOR_PRESENTATION_TIMING") == "1":
                self._presentation_timing.observe(drawable, {
                    "capture_frame_generation": frame_generation,
                    "config_generation": config_generation,
                    "capture_attempt_generation": getattr(self, "_capture_attempt_generation", 0),
                    "source_display_seconds": source_display_seconds,
                    "capture_received_monotonic_seconds": capture_received_seconds,
                    "pre_encode_monotonic_seconds": time.monotonic(),
                    "sck_requested_fps": _SCK_TARGET_FPS,
                })

            warp_start = time.monotonic()
            completion = {}
            with self._lock:
                if getattr(self, "_awaiting_resume_frame", False) and not self._resume_frame_pending:
                    self._resume_frame_pending = True
                    resume_epoch = self._presentation_epoch
            if resume_epoch is not None:
                from PyObjCTools import AppHelper
                completion["on_completed"] = lambda success: AppHelper.callAfter(
                    self._resume_frame_completed, resume_epoch, success)
            did_present = self._pipeline.warp_to_drawable(
                iosurface,
                drawable,
                width=w,
                height=h,
                shell_config=warp_configs if len(warp_configs) > 1 else warp_configs[0],
                **completion,
            )
            if not did_present and resume_epoch is not None:
                self._resume_frame_completed(resume_epoch, False)
            warp_end = time.monotonic()
            dispatch_snapshot = getattr(self._pipeline, "warp_dispatches_by_client_snapshot", None)
            warp_dispatches_by_client = dispatch_snapshot() if callable(dispatch_snapshot) else {}
            with self._lock:
                self._warp_to_drawable_calls += 1
                self._total_warp_to_drawable_ms += max(
                    (warp_end - warp_start) * 1000.0,
                    0.0,
                )

            if did_present:
                callbacks_to_fire = []
                with self._lock:
                    was_first = self._presented_count == 0
                    self._presented_count += 1
                    self._interval_presented += 1
                    self._rendered_frame_generation = frame_generation
                    self._rendered_config_generation = config_generation
                    if was_first:
                        cb = getattr(self, "_on_first_present", None)
                        self._on_first_present = None
                        if cb is not None:
                            callbacks_to_fire.append(cb)
                    remaining_callbacks = []
                    for target_generation, cb in self._present_callbacks:
                        if config_generation >= target_generation:
                            callbacks_to_fire.append(cb)
                        else:
                            remaining_callbacks.append((target_generation, cb))
                    self._present_callbacks = remaining_callbacks
                for cb in callbacks_to_fire:
                    try:
                        cb()
                    except Exception:
                        pass
                self._record_optical_witness_presents(
                    warp_configs,
                    frame_generation=frame_generation,
                    config_generation=config_generation,
                    warp_dispatches_by_client=warp_dispatches_by_client,
                )
                present_end = time.monotonic()
                with self._lock:
                    self._total_presented_frame_ms += max(
                        (present_end - present_start) * 1000.0,
                        0.0,
                    )
                    if self._last_presented_at is not None:
                        self._total_presented_interval_ms += max(
                            (present_end - self._last_presented_at) * 1000.0,
                            0.0,
                        )
                    self._last_presented_at = present_end
            elif self._frame_count <= 5:
                logger.info("Compositor tick[%d]: warp_to_drawable returned False", self._frame_count)
        except Exception:
            if resume_epoch is not None:
                self._resume_frame_completed(resume_epoch, False)
            if self._frame_count <= 10:
                logger.info("Compositor tick[%d] failed", self._frame_count, exc_info=True)
        finally:
            tick_end = time.monotonic()
            with self._lock:
                self._total_compositor_tick_ms += max(
                    (tick_end - tick_start) * 1000.0,
                    0.0,
                )

    def _record_optical_witness_presents(
        self,
        shell_configs: list[dict],
        *,
        frame_generation: int,
        config_generation: int,
        warp_dispatches_by_client: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        if not os.environ.get("SPOKE_COMMAND_OVERLAY_TRACE_PATH", "").strip():
            return
        with self._capture_start_lock:
            attempt = self._capture_attempt
            capture_attempt_generation = int(self._capture_attempt_generation)
            capture_state = "idle" if attempt is None else str(attempt.state)
        with self._lock:
            presented_count = int(self._presented_count)
        dispatches_by_client = warp_dispatches_by_client or {}
        for config in shell_configs:
            client_id = str(config.get("client_id") or "")
            optical_field = config.get("optical_field")
            if not client_id or not isinstance(optical_field, dict):
                continue
            state = optical_field.get("transition_phase", optical_field.get("state"))
            if not config.get("visible"):
                continue
            client_generation = int(config.get("generation", 0))
            dispatch_outcome = dispatches_by_client.get(client_id, {})
            dispatch_count = dispatch_outcome.get("dispatch_count", 0)
            dispatch_skip_reason = dispatch_outcome.get("skip_reason", "client_dispatch_outcome_missing")
            receipt_generation = (
                client_generation,
                int(config_generation),
                capture_attempt_generation,
                str(state or ""),
                dispatch_count,
                dispatch_skip_reason,
            )
            if self._last_optical_witness_receipts.get(client_id) == receipt_generation:
                continue
            self._last_optical_witness_receipts[client_id] = receipt_generation
            enqueue_command_overlay_trace(
                "optical.witness.present",
                consumer_id=client_id,
                client_generation=client_generation,
                requested_config_generation=int(config_generation),
                rendered_config_generation=int(config_generation),
                capture_attempt_generation=capture_attempt_generation,
                capture_state=capture_state,
                capture_frame_generation=int(frame_generation),
                rendered_frame_generation=int(frame_generation),
                presented_count=presented_count,
                warp_applied=(
                    isinstance(dispatch_count, int)
                    and dispatch_count > 0
                    and dispatch_outcome.get("composited_to_drawable_texture") is True
                ),
                warp_dispatch_count=dispatch_count,
                warp_composited_to_drawable=dispatch_outcome.get("composited_to_drawable_texture") is True,
                warp_skip_reason=(
                    dispatch_outcome.get("skip_reason", "client_dispatch_outcome_missing")
                    if not dispatch_count
                    else None
                    if dispatch_outcome.get("composited_to_drawable_texture") is True
                    else "dispatch_not_composited_to_drawable"
                ),
                visible=True,
                optical_field_state=optical_field.get("state"),
                transition_phase=state,
                optical_config={
                    key: config[key]
                    for key in (
                        "warp_mode",
                        "core_magnification",
                        "ring_amplitude_points",
                        "tail_amplitude_points",
                        "mip_blur_strength",
                        "scar_amount",
                        "bleed_zone_frac",
                        "exterior_mix_width_points",
                        "x_squeeze",
                        "y_squeeze",
                    )
                    if key in config
                },
            )


class _CompositorRendererProxy:
    """Minimal proxy so _ScreenCaptureKitStreamOutput can deliver frames."""

    def __init__(self, compositor: FullScreenCompositor, bridge: dict, *, attempt=None):
        self._compositor = compositor
        self._bridge = bridge
        self._attempt = attempt
        self._diag_n = 0

    def _consume_sample_buffer(self, sample_buffer, output_type):
        """Extract IOSurface from SCK sample buffer and submit to compositor."""
        bridge = self._bridge
        self._diag_n += 1

        if sample_buffer is None:
            return
        # Unwrap PyObjCPointer
        if hasattr(sample_buffer, "pointerAsInteger"):
            try:
                ptr = sample_buffer.pointerAsInteger
                sample_buffer = objc.objc_object(c_void_p=ptr)
            except Exception:
                return

        cv_lib = bridge.get("_cv_lib")
        if cv_lib is None:
            return

        # Try native bridge first, then direct bridge, then ctypes
        pb = None
        native_get = bridge.get("_native_GetImageBuffer")
        direct_get = bridge.get("_cm_direct_GetImageBuffer")
        if native_get is not None:
            try:
                pb = native_get(sample_buffer)
            except Exception:
                pb = None
        if pb is None and direct_get is not None:
            try:
                pb = direct_get(sample_buffer)
            except Exception:
                pb = None
        if pb is None:
            cm_lib = bridge.get("_cm_lib")
            if cm_lib is not None:
                raw_sb = objc.pyobjc_id(sample_buffer)
                pb_ptr = cm_lib.CMSampleBufferGetImageBuffer(raw_sb)
                if pb_ptr:
                    pb = objc.objc_object(c_void_p=pb_ptr)

        if pb is None:
            if self._diag_n <= 5:
                logger.info("Compositor frame[%d]: no pixel buffer", self._diag_n)
            return

        raw_pb = objc.pyobjc_id(pb)
        ios = cv_lib.CVPixelBufferGetIOSurface(raw_pb)
        if not ios:
            if self._diag_n <= 5:
                logger.info("Compositor frame[%d]: no IOSurface", self._diag_n)
            return

        ios_obj = objc.objc_object(c_void_p=ios)
        cv_lib.CVPixelBufferGetWidth.argtypes = [ctypes.c_void_p]
        cv_lib.CVPixelBufferGetWidth.restype = ctypes.c_size_t
        cv_lib.CVPixelBufferGetHeight.argtypes = [ctypes.c_void_p]
        cv_lib.CVPixelBufferGetHeight.restype = ctypes.c_size_t
        w = int(cv_lib.CVPixelBufferGetWidth(raw_pb))
        h = int(cv_lib.CVPixelBufferGetHeight(raw_pb))

        if self._diag_n <= 8:
            # Log pixel format to verify BGRA delivery
            pf = 0
            try:
                cv_lib.CVPixelBufferGetPixelFormatType.argtypes = [ctypes.c_void_p]
                cv_lib.CVPixelBufferGetPixelFormatType.restype = ctypes.c_uint32
                pf = cv_lib.CVPixelBufferGetPixelFormatType(raw_pb)
            except Exception:
                pass
            pf_str = pf.to_bytes(4, 'big').decode('ascii', errors='replace') if pf else '?'
            logger.info("Compositor frame[%d]: %dx%d IOSurface ptr=%s pb=%s fmt=%s(%d)", self._diag_n, w, h, hex(ios), hex(objc.pyobjc_id(pb)), pf_str, pf)

        if w > 0 and h > 0:
            from .presentation_timing import capture_display_seconds

            source_time = (
                capture_display_seconds(sample_buffer, bridge)
                if os.environ.get("SPOKE_COMPOSITOR_PRESENTATION_TIMING") == "1" else None
            )
            self._compositor.submit_iosurface(
                ios_obj, width=w, height=h, pixel_buffer=pb, source_display_seconds=source_time,
                **({"capture_attempt": self._attempt} if self._attempt is not None else {}),
            )


def _display_id_from_registry_key(registry_key: tuple[str, int]) -> int | str:
    kind, value = registry_key
    if kind == "display":
        return int(value)
    return f"{kind}:{value}"


def _snapshot_to_shell_config(snapshot: OverlayRenderSnapshot) -> dict:
    config = {
        "client_id": snapshot.identity.client_id,
        "role": snapshot.identity.role,
        "generation": snapshot.generation,
        "visible": snapshot.visible,
        "z_index": snapshot.z_index,
        "center_x": snapshot.geometry.center_x,
        "center_y": snapshot.geometry.center_y,
        "content_width_points": snapshot.geometry.content_width_points,
        "content_height_points": snapshot.geometry.content_height_points,
        "corner_radius_points": snapshot.geometry.corner_radius_points,
        "cut_radius_points": snapshot.geometry.cut_radius_points,
        "band_width_points": snapshot.geometry.band_width_points,
        "tail_width_points": snapshot.geometry.tail_width_points,
        "initial_brightness": snapshot.material.initial_brightness,
        "min_brightness": snapshot.material.min_brightness,
        "gpu_material_enabled": snapshot.material.gpu_material_enabled,
        "gpu_material_brightness": snapshot.material.gpu_material_brightness,
        "gpu_material_opacity": snapshot.material.gpu_material_opacity,
        "gpu_material_feather_points": snapshot.material.gpu_material_feather_points,
        "gpu_material_fill_overscan_points": snapshot.material.gpu_material_fill_overscan_points,
        "gpu_material_base_width_points": snapshot.material.gpu_material_base_width_points,
        "gpu_material_base_height_points": snapshot.material.gpu_material_base_height_points,
        "gpu_material_base_corner_radius_points": snapshot.material.gpu_material_base_corner_radius_points,
        "gpu_material_height_frac": snapshot.material.gpu_material_height_frac,
        "gpu_material_text_contrast_bias": snapshot.material.gpu_material_text_contrast_bias,
        "gpu_material_ridge_emphasis": snapshot.material.gpu_material_ridge_emphasis,
        "core_magnification": snapshot.material.core_magnification,
        "ring_amplitude_points": snapshot.material.ring_amplitude_points,
        "tail_amplitude_points": snapshot.material.tail_amplitude_points,
        "mip_blur_strength": snapshot.material.mip_blur_strength,
        "warp_mode": snapshot.material.warp_mode,
        "scar_amount": snapshot.material.scar_amount,
        "scar_seam_length_frac": snapshot.material.scar_seam_length_frac,
        "scar_seam_thickness_frac": snapshot.material.scar_seam_thickness_frac,
        "scar_seam_focus_frac": snapshot.material.scar_seam_focus_frac,
        "scar_vertical_grip": snapshot.material.scar_vertical_grip,
        "scar_horizontal_grip": snapshot.material.scar_horizontal_grip,
        "scar_axis_rotation": snapshot.material.scar_axis_rotation,
        "scar_mirrored_lip": snapshot.material.scar_mirrored_lip,
        "cleanup_blur_radius_points": snapshot.material.cleanup_blur_radius_points,
        "debug_visualize": snapshot.material.debug_visualize,
        "debug_grid_spacing_points": snapshot.material.debug_grid_spacing_points,
    }
    if snapshot.presentation_layer is not None:
        config["presentation_layer"] = snapshot.presentation_layer
        config["presentation_order"] = int(snapshot.presentation_order)
        config["visibility_scope"] = snapshot.visibility_scope
    if snapshot.presentation_generation is not None:
        config["presentation_generation"] = int(snapshot.presentation_generation)
    if snapshot.presentation_requested_state is not None:
        config["presentation_requested_state"] = snapshot.presentation_requested_state
    if snapshot.presentation_publisher_state is not None:
        config["presentation_publisher_state"] = snapshot.presentation_publisher_state
    if snapshot.include_carrier_window_in_capture:
        config["include_carrier_window_in_capture"] = True
    if snapshot.clip_captured_carrier_to_shell:
        config["clip_captured_carrier_to_shell"] = True
    for key in (
        "bleed_zone_frac",
        "exterior_mix_width_points",
        "x_squeeze",
        "y_squeeze",
    ):
        value = getattr(snapshot.material, key)
        if value is not None:
            config[key] = value
    if snapshot.excluded_window_ids:
        config["excluded_window_ids"] = tuple(snapshot.excluded_window_ids)
    if snapshot.optical_field is not None:
        config["optical_field"] = dict(snapshot.optical_field)
    return config


def _snapshot_from_shell_config(
    identity: OverlayClientIdentity,
    shell_config: dict,
    *,
    generation: int,
    excluded_window_ids: tuple[int, ...] = (),
) -> OverlayRenderSnapshot:
    config = dict(shell_config)

    def _optional_float(key: str) -> float | None:
        if key not in config or config[key] is None:
            return None
        return float(config[key])

    geometry = OpticalShellGeometrySnapshot(
        center_x=float(config.get("center_x", 0.0)),
        center_y=float(config.get("center_y", 0.0)),
        content_width_points=float(config.get("content_width_points", 0.0)),
        content_height_points=float(config.get("content_height_points", 0.0)),
        corner_radius_points=float(config.get("corner_radius_points", 0.0)),
        cut_radius_points=float(config.get("cut_radius_points", config.get("corner_radius_points", 0.0))),
        band_width_points=float(config.get("band_width_points", 0.0)),
        tail_width_points=float(config.get("tail_width_points", 0.0)),
    )
    material = OpticalShellMaterialSnapshot(
        initial_brightness=float(config.get("initial_brightness", 0.5)),
        min_brightness=float(config.get("min_brightness", 0.0)),
        gpu_material_enabled=float(config.get("gpu_material_enabled", 0.0)),
        gpu_material_brightness=float(
            config.get("gpu_material_brightness", config.get("initial_brightness", 0.5))
        ),
        gpu_material_opacity=float(config.get("gpu_material_opacity", 1.0)),
        gpu_material_feather_points=float(config.get("gpu_material_feather_points", 0.0)),
        gpu_material_fill_overscan_points=float(
            config.get("gpu_material_fill_overscan_points", 0.0)
        ),
        gpu_material_base_width_points=float(
            config.get("gpu_material_base_width_points", config.get("content_width_points", 0.0))
        ),
        gpu_material_base_height_points=float(
            config.get("gpu_material_base_height_points", config.get("content_height_points", 0.0))
        ),
        gpu_material_base_corner_radius_points=float(
            config.get("gpu_material_base_corner_radius_points", config.get("corner_radius_points", 0.0))
        ),
        gpu_material_height_frac=float(config.get("gpu_material_height_frac", 1.0)),
        gpu_material_text_contrast_bias=float(
            config.get("gpu_material_text_contrast_bias", 0.5)
        ),
        gpu_material_ridge_emphasis=float(config.get("gpu_material_ridge_emphasis", 0.5)),
        core_magnification=float(config.get("core_magnification", 1.0)),
        ring_amplitude_points=float(config.get("ring_amplitude_points", 0.0)),
        tail_amplitude_points=float(config.get("tail_amplitude_points", 0.0)),
        mip_blur_strength=float(config.get("mip_blur_strength", 1.0)),
        warp_mode=float(config.get("warp_mode", 0.0)),
        scar_amount=float(config.get("scar_amount", 0.0)),
        scar_seam_length_frac=float(config.get("scar_seam_length_frac", 0.70)),
        scar_seam_thickness_frac=float(config.get("scar_seam_thickness_frac", 0.15)),
        scar_seam_focus_frac=float(config.get("scar_seam_focus_frac", 0.34)),
        scar_vertical_grip=float(config.get("scar_vertical_grip", 0.20)),
        scar_horizontal_grip=float(config.get("scar_horizontal_grip", 0.07)),
        scar_axis_rotation=float(config.get("scar_axis_rotation", 0.0)),
        scar_mirrored_lip=float(config.get("scar_mirrored_lip", 0.0)),
        bleed_zone_frac=_optional_float("bleed_zone_frac"),
        exterior_mix_width_points=_optional_float("exterior_mix_width_points"),
        x_squeeze=_optional_float("x_squeeze"),
        y_squeeze=_optional_float("y_squeeze"),
        cleanup_blur_radius_points=float(config.get("cleanup_blur_radius_points", 0.0)),
        debug_visualize=bool(config.get("debug_visualize", False)),
        debug_grid_spacing_points=float(config.get("debug_grid_spacing_points", 18.0)),
    )
    optical_field = None
    if isinstance(config.get("optical_field"), dict):
        optical_field = MappingProxyType(dict(config["optical_field"]))
    return OverlayRenderSnapshot(
        identity=identity,
        generation=generation,
        visible=bool(config.get("visible", True)),
        geometry=geometry,
        material=material,
        excluded_window_ids=tuple(int(v) for v in config.get("excluded_window_ids", excluded_window_ids)),
        z_index=int(config.get("z_index", 0)),
        presentation_layer=(
            str(config["presentation_layer"])
            if config.get("presentation_layer") is not None
            else None
        ),
        presentation_order=int(config.get("presentation_order", 0)),
        visibility_scope=str(config.get("visibility_scope", "independent")),
        presentation_generation=(
            int(config["presentation_generation"])
            if config.get("presentation_generation") is not None
            else None
        ),
        presentation_requested_state=(
            str(config["presentation_requested_state"])
            if config.get("presentation_requested_state") is not None
            else None
        ),
        presentation_publisher_state=(
            str(config["presentation_publisher_state"])
            if config.get("presentation_publisher_state") is not None
            else None
        ),
        include_carrier_window_in_capture=bool(
            config.get("include_carrier_window_in_capture", False)
        ),
        clip_captured_carrier_to_shell=bool(
            config.get("clip_captured_carrier_to_shell", False)
        ),
        optical_field=optical_field,
    )


def _frame_strip_manifest_from_snapshot(snapshot: OverlayRenderSnapshot) -> dict[str, Any]:
    config = _snapshot_to_shell_config(snapshot)
    optical_field = dict(config.get("optical_field", {}))
    transition_phase = optical_field.get("transition_phase", optical_field.get("state", "rest"))
    return {
        "client_id": snapshot.identity.client_id,
        "frame_index": snapshot.generation,
        "generation": snapshot.generation,
        "visible": bool(snapshot.visible),
        "z_index": int(snapshot.z_index),
        "transition": {
            "phase": transition_phase,
            "state": optical_field.get("state", "rest"),
            "slot": optical_field.get("slot", "rest"),
        },
        "optical_field": optical_field,
        "geometry": {
            "center_x": config["center_x"],
            "center_y": config["center_y"],
            "content_width_points": config["content_width_points"],
            "content_height_points": config["content_height_points"],
            "corner_radius_points": config["corner_radius_points"],
            "cut_radius_points": config["cut_radius_points"],
            "band_width_points": config["band_width_points"],
            "tail_width_points": config["tail_width_points"],
        },
    }


class OverlayCompositorRegistry:
    def host_for_screen(self, screen) -> "OverlayCompositorHost":
        registry_key = _screen_registry_key(screen)
        host = _shared_overlay_hosts.get(registry_key)
        if host is None:
            host = OverlayCompositorHost(registry_key, screen)
            _shared_overlay_hosts[registry_key] = host
        else:
            host._screen = screen
            host._compositor._screen = screen
        return host

    def release_empty_hosts(self) -> None:
        for registry_key, host in list(_shared_overlay_hosts.items()):
            if not host.client_count:
                host._compositor.stop()
                _shared_overlay_hosts.pop(registry_key, None)


class OverlayCompositorHost:
    def __init__(self, registry_key, screen):
        self._registry_key = registry_key
        self._screen = screen
        self._display_id = _display_id_from_registry_key(registry_key)
        self._compositor = FullScreenCompositor(screen)
        self._clients: dict[str, dict] = {}
        self._started = False
        self._start_pending = False
        self._capture_state = "idle"
        self._start_generation = 0
        self._state_lock = threading.RLock()

    @property
    def display_id(self) -> int | str:
        return self._display_id

    @property
    def client_count(self) -> int:
        with self._state_lock:
            return len(self._clients)

    def register_client(
        self, identity: OverlayClientIdentity, *, window, content_view, on_capture_state=None
    ) -> "OverlayCompositorClient":
        current_state = None
        current_error = None
        with self._state_lock:
            if not self._clients and not self._started and not self._start_pending:
                self._capture_state = "idle"
            entry = self._clients.get(identity.client_id)
            if entry is None:
                entry = {
                    "identity": identity,
                    "window": window,
                    "content_view": content_view,
                    "snapshot": None,
                    "generation": 0,
                    "client": None,
                    "on_capture_state": on_capture_state,
                }
                self._clients[identity.client_id] = entry
            else:
                entry["identity"] = identity
                entry["window"] = window
                entry["content_view"] = content_view
                entry["on_capture_state"] = on_capture_state
            client = entry.get("client")
            if client is None or getattr(client, "_host", None) is not self:
                client = OverlayCompositorClient(self, identity)
                entry["client"] = client
            else:
                client.identity = identity
                client._client_id = identity.client_id
            if callable(on_capture_state) and self._capture_state in {"started", "failed", "cancelled"}:
                current_state = self._capture_state
                if current_state == "failed":
                    current_error = getattr(self._compositor, "capture_start_error", None)
        if current_state is not None:
            try:
                on_capture_state(
                    current_state,
                    None if current_error is None else str(current_error),
                )
            except Exception:
                logger.debug("Overlay capture-state observer failed during registration", exc_info=True)
        return client

    def unregister_client(self, client_id: str) -> None:
        self.release_client(client_id)

    def publish(self, snapshot: OverlayRenderSnapshot) -> bool:
        entry = self._clients.get(snapshot.identity.client_id)
        if entry is None:
            return False
        entry["identity"] = snapshot.identity
        entry["snapshot"] = snapshot
        entry["generation"] = max(int(entry.get("generation", 0)), snapshot.generation)
        if not self._sync_host(start_if_needed=True):
            entry["snapshot"] = None
            if not any(client.get("snapshot") is not None for client in self._clients.values()):
                _shared_overlay_hosts.pop(self._registry_key, None)
            return False
        return True

    def add_client(self, client_id: str, window, content_view, shell_config: dict) -> bool:
        role = str(shell_config.get("role") or "assistant")
        identity = OverlayClientIdentity(
            client_id=client_id,
            display_id=self.display_id,
            role=role,
        )
        client = self.register_client(identity, window=window, content_view=content_view)
        return client.update_shell_config(shell_config)

    def update_client_config(self, client_id: str, shell_config: dict) -> bool:
        entry = self._clients.get(client_id)
        if entry is None:
            return False
        generation = int(entry.get("generation", 0)) + 1
        window_ids = self._window_ids_for_entry(entry)
        snapshot = _snapshot_from_shell_config(
            entry["identity"],
            shell_config,
            generation=generation,
            excluded_window_ids=tuple(window_ids),
        )
        return self.publish(snapshot)

    def update_client_configs(self, client_configs: dict[str, dict]) -> bool:
        """Publish several client configs with one compositor-visible state swap."""
        if not client_configs:
            return True
        updates: list[tuple[str, dict, OverlayRenderSnapshot]] = []
        previous: dict[str, tuple[OverlayRenderSnapshot | None, int]] = {}
        for client_id, shell_config in client_configs.items():
            entry = self._clients.get(client_id)
            if entry is None:
                return False
            generation = int(entry.get("generation", 0)) + 1
            window_ids = self._window_ids_for_entry(entry)
            snapshot = _snapshot_from_shell_config(
                entry["identity"],
                shell_config,
                generation=generation,
                excluded_window_ids=tuple(window_ids),
            )
            previous[client_id] = (entry.get("snapshot"), int(entry.get("generation", 0)))
            updates.append((client_id, shell_config, snapshot))
        for client_id, _shell_config, snapshot in updates:
            entry = self._clients[client_id]
            entry["identity"] = snapshot.identity
            entry["snapshot"] = snapshot
            entry["generation"] = max(int(entry.get("generation", 0)), snapshot.generation)
        if not self._sync_host(start_if_needed=True):
            for client_id, (snapshot, generation) in previous.items():
                entry = self._clients.get(client_id)
                if entry is not None:
                    entry["snapshot"] = snapshot
                    entry["generation"] = generation
            if not any(client.get("snapshot") is not None for client in self._clients.values()):
                _shared_overlay_hosts.pop(self._registry_key, None)
            return False
        return True

    def update_client_config_key(self, client_id: str, key: str, value) -> bool:
        entry = self._clients.get(client_id)
        if entry is None:
            return False
        snapshot = entry.get("snapshot")
        if snapshot is None:
            return False
        config = _snapshot_to_shell_config(snapshot)
        config[key] = value
        return self.update_client_config(client_id, config)

    def set_client_visibility(self, client_id: str, visible: bool) -> bool:
        entry = self._clients.get(client_id)
        if entry is None:
            return False
        snapshot = entry.get("snapshot")
        if snapshot is None:
            return False
        desired_visible = bool(visible)
        if bool(snapshot.visible) == desired_visible:
            self._set_compositor_window_visible(
                any(
                    bool(entry.get("snapshot") and entry["snapshot"].visible)
                    for entry in self._clients.values()
                )
            )
            return True
        updated = self.update_client_config_key(client_id, "visible", desired_visible)
        if not updated:
            return False
        self._set_compositor_window_visible(
            any(
                bool(entry.get("snapshot") and entry["snapshot"].visible)
                for entry in self._clients.values()
            )
        )
        return True

    def release_client(self, client_id: str) -> None:
        with self._state_lock:
            self._clients.pop(client_id, None)
            if self._clients:
                has_clients = True
                should_stop = False
            else:
                has_clients = False
                should_stop = self._started or self._start_pending
                self._start_generation += 1
                self._started = False
                self._start_pending = False
                self._capture_state = "cancelled"
        if has_clients:
            self._sync_host()
            return
        if should_stop:
            try:
                self._compositor.suspend()
            except Exception:
                logger.debug("Failed to stop shared overlay compositor host", exc_info=True)

    @property
    def capture_start_state(self) -> str:
        with self._state_lock:
            return self._capture_state

    def _on_capture_state(self, generation: int, state: str, error=None) -> None:
        with self._state_lock:
            if generation != self._start_generation:
                return
            if (
                state != "pending"
                and not self._start_pending
                and not (state == "failed" and self._capture_state == "cancelled")
            ):
                return
            self._capture_state = state
            self._start_pending = state == "pending"
            self._started = state == "started"
            callbacks = [
                entry.get("on_capture_state") for entry in self._clients.values()
                if callable(entry.get("on_capture_state"))
            ]
        error_text = None if error is None else str(error)
        for callback in callbacks:
            try:
                callback(state, error_text)
            except Exception:
                logger.debug("Overlay capture-state observer failed", exc_info=True)

    def render_snapshots(self) -> tuple[OverlayRenderSnapshot, ...]:
        snapshots = [entry["snapshot"] for entry in self._clients.values() if entry.get("snapshot") is not None]
        return tuple(
            sorted(
                snapshots,
                key=lambda snapshot: (
                    int(snapshot.presentation_order) if snapshot.presentation_layer else 0,
                    int(snapshot.z_index),
                    snapshot.identity.client_id,
                ),
            )
        )

    def _shell_snapshots_for_compositor(self) -> tuple[OverlayRenderSnapshot, ...]:
        return tuple(snapshot for snapshot in self.render_snapshots() if snapshot.visible)

    def sample_brightness(self, client_id: str) -> float:
        entry = self._clients.get(client_id)
        if entry is None or entry.get("snapshot") is None:
            return 0.5
        config = _snapshot_to_shell_config(entry["snapshot"])
        sampler = getattr(self._compositor, "sample_brightness_for_config", None)
        if callable(sampler):
            return float(sampler(config))
        return float(getattr(self._compositor, "sampled_brightness", 0.5))

    def refresh_brightness(self, client_id: str) -> None:
        entry = self._clients.get(client_id)
        if entry is None or entry.get("snapshot") is None:
            return
        config = _snapshot_to_shell_config(entry["snapshot"])
        sampler = getattr(self._compositor, "sample_brightness_for_config", None)
        if callable(sampler):
            sampler(config)
            return
        refresher = getattr(self._compositor, "refresh_brightness", None)
        if callable(refresher):
            refresher()

    def sampled_brightness_for_client(self, client_id: str) -> float:
        return self.sample_brightness(client_id)

    def refresh_brightness_for_client(self, client_id: str) -> None:
        self.refresh_brightness(client_id)

    @property
    def presented_count(self) -> int:
        return int(getattr(self._compositor, "presented_count", 0))

    def diagnostics_snapshot(self) -> dict[str, float | int]:
        diagnostics = getattr(self._compositor, "diagnostics_snapshot", None)
        if callable(diagnostics):
            return dict(diagnostics())
        return {
            "capture_frames": 0,
            "capture_fps": 0.0,
            "display_link_ticks": 0,
            "display_link_fps": 0.0,
            "presented_frames": self.presented_count,
            "presented_fps": 0.0,
            "skipped_frames": 0,
            "duplicate_frames": 0,
            "brightness_samples": 0,
            "windowserver_brightness_samples": 0,
            "avg_capture_frame_interval_ms": 0.0,
            "avg_display_link_interval_ms": 0.0,
            "avg_presented_interval_ms": 0.0,
            "avg_brightness_sample_interval_ms": 0.0,
            "avg_compositor_tick_ms": 0.0,
            "avg_presented_frame_ms": 0.0,
            "avg_warp_to_drawable_ms": 0.0,
            "avg_brightness_sample_ms": 0.0,
            "avg_windowserver_brightness_sample_ms": 0.0,
        }

    def debug_snapshot(self) -> dict:
        clients = []
        frame_strips = []
        for snapshot in self.render_snapshots():
            client_snapshot = {"client_id": snapshot.identity.client_id}
            client_snapshot.update(_snapshot_to_shell_config(snapshot))
            clients.append(client_snapshot)
            frame_strips.append(_frame_strip_manifest_from_snapshot(snapshot))
        return {
            "client_count": len(clients),
            "clients": clients,
            "frame_strips": frame_strips,
            "diagnostics": self.diagnostics_snapshot(),
        }

    def _window_ids_for_entry(self, entry: dict) -> list[int]:
        window_ids = []
        window = entry.get("window")
        try:
            window_ids.append(int(window.windowNumber()))
        except Exception:
            pass
        return window_ids

    def _set_compositor_window_visible(self, visible: bool) -> None:
        window = getattr(self._compositor, "_window", None)
        if window is None:
            return
        if visible and getattr(self._compositor, "_awaiting_resume_frame", False):
            return
        try:
            if hasattr(window, "setAlphaValue_"):
                window.setAlphaValue_(1.0 if visible else 0.0)
            if visible and hasattr(window, "orderFrontRegardless"):
                window.orderFrontRegardless()
        except Exception:
            logger.debug("Failed to update shared overlay compositor visibility", exc_info=True)

    def _sync_host(self, start_if_needed: bool = False) -> bool:
        overlay_window_ids = []
        seen_window_ids: set[int] = set()

        def add_excluded_window_id(window_id) -> None:
            try:
                normalized = int(window_id)
            except Exception:
                return
            if normalized in seen_window_ids:
                return
            seen_window_ids.add(normalized)
            overlay_window_ids.append(normalized)

        for entry in self._clients.values():
            snapshot = entry.get("snapshot")
            if (
                snapshot is not None
                and getattr(snapshot, "include_carrier_window_in_capture", False)
            ):
                continue
            for window_id in self._window_ids_for_entry(entry):
                add_excluded_window_id(window_id)
            if snapshot is not None:
                for window_id in getattr(snapshot, "excluded_window_ids", ()):
                    add_excluded_window_id(window_id)
        shell_configs = [
            _snapshot_to_shell_config(snapshot)
            for snapshot in self._shell_snapshots_for_compositor()
        ]
        set_excluded = getattr(self._compositor, "set_excluded_window_ids", None)
        if callable(set_excluded):
            set_excluded(overlay_window_ids)
        if not shell_configs:
            with self._state_lock:
                should_stop = self._started or self._start_pending
                self._start_generation += 1
                self._started = False
                self._start_pending = False
                self._capture_state = "cancelled"
            if should_stop:
                try:
                    self._compositor.suspend()
                except Exception:
                    logger.debug("Failed to stop shared overlay compositor host", exc_info=True)
            update_all = getattr(self._compositor, "update_shell_configs", None)
            if callable(update_all):
                update_all([])
            return True
        with self._state_lock:
            should_start = start_if_needed and not self._started and not self._start_pending
            if should_start:
                self._start_generation += 1
                generation = self._start_generation
                self._capture_state = "pending"
                self._start_pending = True
                self._started = False
        if should_start:
            try:
                started = self._compositor.start(
                    shell_configs[0],
                    on_capture_state=lambda state, error=None: self._on_capture_state(
                        generation, state, error
                    ),
                )
            except Exception as exc:
                logger.info("Shared overlay capture start raised", exc_info=True)
                self._on_capture_state(generation, "failed", exc)
                return False
            if not started:
                self._on_capture_state(generation, "failed", "capture start request rejected")
                return False
        update_all = getattr(self._compositor, "update_shell_configs", None)
        if callable(update_all):
            update_all(shell_configs)
        elif shell_configs and hasattr(self._compositor, "update_shell_config"):
            self._compositor.update_shell_config(shell_configs[0])
        return True


_SharedOverlayHost = OverlayCompositorHost


class OverlayCompositorClient:
    def __init__(self, host: OverlayCompositorHost, identity: OverlayClientIdentity | str):
        self._host = host
        if isinstance(identity, OverlayClientIdentity):
            self.identity = identity
        else:
            display_id = getattr(host, "display_id", "unknown")
            self.identity = OverlayClientIdentity(
                client_id=str(identity),
                display_id=display_id,
                role="assistant",
            )
        self._client_id = self.identity.client_id

    def publish(self, snapshot: OverlayRenderSnapshot) -> bool:
        if self._host is None:
            return False
        return self._host.publish(snapshot)

    def update_shell_config(self, shell_config: dict) -> bool:
        if self._host is None:
            return False
        return self._host.update_client_config(self._client_id, shell_config)

    def update_shell_config_key(self, key: str, value) -> bool:
        if self._host is None:
            return False
        return self._host.update_client_config_key(self._client_id, key, value)

    @property
    def sampled_brightness(self) -> float:
        return self.sample_brightness()

    def sample_brightness(self) -> float:
        if self._host is None:
            return 0.5
        sampler = getattr(self._host, "sample_brightness", None)
        if callable(sampler):
            return sampler(self._client_id)
        legacy_sampler = getattr(self._host, "sampled_brightness_for_client", None)
        if callable(legacy_sampler):
            return legacy_sampler(self._client_id)
        return 0.5

    def refresh_brightness(self) -> None:
        if self._host is None:
            return
        refresher = getattr(self._host, "refresh_brightness", None)
        if callable(refresher):
            refresher(self._client_id)
            return
        legacy_refresher = getattr(self._host, "refresh_brightness_for_client", None)
        if callable(legacy_refresher):
            legacy_refresher(self._client_id)

    @property
    def presented_count(self) -> int:
        if self._host is None:
            return 0
        count = getattr(self._host, "presented_count", 0)
        if callable(count):
            count = count()
        try:
            return int(count)
        except (TypeError, ValueError):
            return 0

    def set_on_first_present(self, callback) -> None:
        """Register a callback invoked once when the compositor first presents.

        The callback fires on the compositor render thread. Callers that need
        main-thread delivery should post from inside the callback.
        """
        if self._host is None:
            return
        compositor = getattr(self._host, "_compositor", None)
        if compositor is not None:
            config_generation = getattr(compositor, "config_generation", None)
            if callable(config_generation):
                try:
                    config_generation = config_generation()
                except Exception:
                    config_generation = None
            if config_generation is None:
                config_generation = getattr(compositor, "_config_generation", None)
            on_config_present = getattr(compositor, "set_on_config_present", None)
            if callable(on_config_present):
                on_config_present(
                    callback,
                    min_config_generation=config_generation,
                )
                return
            compositor._on_first_present = callback
            # If the compositor already presented before the callback was
            # set, fire it immediately — the render-thread check for
            # was_first would never trigger.
            if getattr(compositor, "_presented_count", 0) > 0:
                compositor._on_first_present = None
                if callback is not None:
                    try:
                        callback()
                    except Exception:
                        pass

    def diagnostics_snapshot(self) -> dict[str, float | int]:
        if self._host is None:
            return {}
        diagnostics = getattr(self._host, "diagnostics_snapshot", None)
        if callable(diagnostics):
            return dict(diagnostics())
        return {}

    def release(self) -> None:
        self.stop()

    def stop(self) -> None:
        if self._host is None:
            return
        host = self._host
        self._host = None
        host.release_client(self._client_id)


_OverlayCompositorSession = OverlayCompositorClient


def start_overlay_compositor(
    *,
    screen,
    window,
    content_view,
    shell_config,
    client_id: str = "assistant.command",
    role: str = "assistant",
    registry: OverlayCompositorRegistry | None = None,
):
    registry = registry or OverlayCompositorRegistry()
    host = registry.host_for_screen(screen)
    identity = OverlayClientIdentity(
        client_id=client_id,
        display_id=host.display_id,
        role=role,
    )
    session = host.register_client(identity, window=window, content_view=content_view)
    if not session.update_shell_config(shell_config):
        return None
    return session
