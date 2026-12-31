"""Entry point for spoke — macOS global hold-to-dictate.

Run with:  uv run spoke
    or:    uv run python -m spoke

Configure via environment variables:
    SPOKE_WHISPER_URL          Sidecar server URL (optional — if unset, uses local MLX Whisper)
    SPOKE_WHISPER_MODEL        Model name (default: mlx-community/whisper-large-v3-turbo)
    SPOKE_HOLD_MS              Hold threshold in ms (default: 200, must be > 0)
    SPOKE_RESTORE_DELAY_MS     Pasteboard restore delay in ms (default: 1000)
    SPOKE_PARAKEET_MODEL_DIR   Path to FluidInference/parakeet-ctc-110m-coreml clone dir
                               (enables Parakeet CoreML/ANE preview model in the menu)
"""

from __future__ import annotations

from contextlib import nullcontext
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import faulthandler
import json
import logging
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import uuid

import objc
from AppKit import (
    NSAlert,
    NSApp,
    NSApplication,
    NSApplicationActivationPolicyAccessory,
    NSTextField,
)
from Foundation import NSMakeRect, NSObject, NSTimer

from .greenroom_notifications import (
    GreenroomPingServer,
    greenroom_url_for_notification,
)

_NS_COMMAND_KEY_MASK = 1 << 20
_NS_KEY_DOWN_MASK = 1 << 10
_DELIVERY_RECEIPT_LOCK = threading.Lock()
_RECORDING_LOAD_SHED_RELEASE_DELAY_S = 0.36
_THROUGHGLASS_ASSISTANT_RESTORE_DELAY_S = 0.48
_THROUGHGLASS_ASSISTANT_RESTORE_POLL_S = 0.08
_AUDIO_CONTENTION_MODE_ENV = "SPOKE_AUDIO_CONTENTION_MODE"
_AUDIO_CONTENTION_MODE_VALUES = frozenset(
    {
        "1",
        "true",
        "yes",
        "on",
        "raw",
        "full",
        "full-buffer",
        "full_buffer",
        "stopped-buffer",
        "stopped_buffer",
    }
)

# Keep _PastableTextField as an alias so existing alloc() calls don't break.
_PastableTextField = NSTextField

_TRAY_DECK_TEXT = "text"
_TRAY_DECK_COORDINATION = "coordination"
_TRAY_DECKS = (_TRAY_DECK_TEXT, _TRAY_DECK_COORDINATION)
_COORDINATION_TRAY_KINDS = frozenset(
    {
        "diaulos_card",
        "directive_inbox_pressure",
    }
)


def _extract_command_error_detail(raw: bytes) -> str | None:
    """Best-effort extraction of a useful provider error message."""
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return text

    def _walk(value):
        if isinstance(value, str):
            value = value.strip()
            return value or None
        if isinstance(value, dict):
            for key in ("message", "detail", "error", "title"):
                found = _walk(value.get(key))
                if found:
                    return found
        if isinstance(value, list):
            for item in value:
                found = _walk(item)
                if found:
                    return found
        return None

    return _walk(payload)


def _format_command_http_error(exc) -> str:
    """Render HTTP provider failures into something the user can act on."""
    reason = getattr(exc, "reason", None) or getattr(exc, "msg", None)
    base = f"HTTP {exc.code}"
    if reason:
        base = f"{base} {reason}"

    detail = None
    try:
        if getattr(exc, "fp", None) is not None:
            detail = _extract_command_error_detail(exc.read())
    except Exception:
        logger.exception("Failed to read command HTTP error body")

    if detail:
        return f"{base} — {detail}"
    return base


def _audio_contention_mode_enabled() -> bool:
    """Whether final transcription should favor custody over latency shortcuts."""
    value = os.environ.get(_AUDIO_CONTENTION_MODE_ENV, "").strip().lower()
    return value in _AUDIO_CONTENTION_MODE_VALUES


def _run_modal_with_paste(alert) -> int:
    """Run an NSAlert modally with Cmd+V/C/X/A support.

    NSAlert modals lack an Edit menu, so standard editing key equivalents
    don't work.  This installs a local event monitor that intercepts
    Cmd+V/C/X/A keyDown events, routes them to the alert window's field
    editor, and swallows all other Cmd+key events so nothing accidentally
    dismisses the dialog.
    """
    from AppKit import NSEvent

    def _handle(event):
        try:
            if event.modifierFlags() & _NS_COMMAND_KEY_MASK:
                chars = event.charactersIgnoringModifiers()
                win = alert.window()
                if win is not None:
                    fr = win.firstResponder()
                    if chars in ("v", "c", "x", "a") and fr is not None:
                        if chars == "v":
                            fr.paste_(None)
                        elif chars == "c":
                            fr.copy_(None)
                        elif chars == "x":
                            fr.cut_(None)
                        elif chars == "a":
                            fr.selectAll_(None)
                # Swallow all Cmd+key so nothing dismisses the dialog.
                return None
        except Exception:
            logger.exception("Alert event monitor handler error")
        return event

    monitor = NSEvent.addLocalMonitorForEventsMatchingMask_handler_(
        _NS_KEY_DOWN_MASK, _handle
    )
    try:
        return alert.runModal()
    finally:
        NSEvent.removeMonitor_(monitor)

from .launch_targets import apply_selected_launch_target_env, publish_launch_admission

try:
    _RUNTIME_LAUNCH_ENV_RECEIPT = apply_selected_launch_target_env(Path.cwd())
except Exception as _launch_admission_error:
    try:
        publish_launch_admission("refused", error=_launch_admission_error)
    except Exception:
        pass
    raise
else:
    publish_launch_admission("admitted", receipt=_RUNTIME_LAUNCH_ENV_RECEIPT)

from .capture import AudioCapture, vad_enabled
from .audio_spool import AudioSpool
from .asr_recovery import WhisperKitRecoveryClient
from .command import CommandClient, _DEFAULT_COMMAND_MODEL, _DEFAULT_COMMAND_URL
from .command_overlay_trace import record_command_overlay_trace
from .converge import TurnCarver, compact_history as compact_converge_history
from .narrator import ThinkingNarrator
from .focus_check import has_focused_text_input
from .handsfree import (
    HandsFreeController,
    HandsFreeState,
    handsfree_env_ready,
    match_voice_command,
)
from .scene_capture import SceneCaptureCache
from .optical_shell_metrics import OpticalShellMetrics
from .coordination_surfaces import (
    CoordinationStack,
    SurfaceEntry,
    SurfaceKind,
    SurfaceTypeRegistry,
    build_default_registry,
    diaulos_surface_from_record,
    derive_operator_ping_tokens,
    layout_operator_ping_token_visuals,
    load_operator_ping_events_from_jsonl,
    text_surface_from_str,
)
from .subagents import SubagentManager, run_search_subagent_query
from .tool_dispatch import execute_tool, get_search_subagent_tool_schemas, get_tool_schemas
from .glow import GlowOverlay
from .inject import inject_text, inject_text_raw, save_pasteboard, restore_pasteboard, set_pasteboard_only
from .input_tap import ENTER_COMMANDS_ENABLED, SpacebarHoldDetector
from .launch_targets import (
    current_launch_target,
    current_launch_target_id,
    iter_launch_targets,
    save_selected_launch_target,
)
from .menubar import MenuBarIcon
from .overlay import TranscriptionOverlay
from .transcribe import TranscriptionClient
from .transcribe_cohere2 import COHERE2_MODEL, Cohere2Client
from .transcribe_local import LocalTranscriptionClient, supports_eager_eval
from .inference_process import InferenceCancelled, InferenceControl
from .transcribe_parakeet import ParakeetCoreMLClient, _PARAKEET_MODEL_ID
from .transcribe_whisper_cpp import (
    WhisperCppCoreMLClient,
    _WHISPER_CPP_COREML_MODEL_ID,
)
from .transcribe_nemotron import NemotronCPUClient, _NEMOTRON_CPU_MODEL_ID
from .transcribe_qwen import LocalQwenClient
from .tts import TTSClient, RemoteTTSClient, CloudTTSClient, GEMINI_VOICES, _DEFAULT_VOICE
from .heartbeat import (
    HeartbeatManager,
    zombie_sweep,
    HEARTBEAT_INTERVAL_S,
    _is_process_alive,
)

logger = logging.getLogger(__name__)

_LOCK_PATH = os.environ.get(
    "SPOKE_LOCK_PATH",
    os.path.expanduser("~/Library/Logs/.spoke.lock"),
)

_DEFAULT_PREVIEW_MODEL = "mlx-community/whisper-base.en-mlx-8bit"
_DEFAULT_TRANSCRIPTION_MODEL = "mlx-community/whisper-medium.en-mlx-8bit"
_DEFAULT_LOCAL_WHISPER_DECODE_TIMEOUT = 30.0
_DEFAULT_LOCAL_WHISPER_EAGER_EVAL = False
_DEFAULT_PREVIEW_REMOTE_TIMEOUT_S = 1.25
_LOCAL_PREVIEW_INTERVAL_S = 0.4
_COMMAND_OVERLAY_LOCAL_PREVIEW_INTERVAL_S = 0.4
_DEFAULT_COMMAND_BACKEND = "local"
_DEFAULT_COMMAND_MODEL_DIR = Path.home() / ".lmstudio" / "models"
_DEFAULT_COMMAND_SIDECAR_URL = ""
_DEFAULT_CLOUD_PROVIDER = "google"
_DEFAULT_CLOUD_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
_DEFAULT_CLOUD_MODEL = "gemini-2.5-flash"
_DEFAULT_OPENROUTER_CLOUD_URL = "https://openrouter.ai/api/v1"
_DEFAULT_OPENROUTER_CLOUD_MODEL = "stepfun/step-3.5-flash:free"
_DEFAULT_TTS_SIDECAR_URL = "http://MacBook-Pro-2.local:9001"
_DEFAULT_WHISPER_SIDECAR_URL = ""
_DEFAULT_WHISPER_CLOUD_URL = "https://api.openai.com"
_DEFAULT_WHISPER_CLOUD_MODEL = "whisper-1"
_COMMAND_OVERLAY_RECALL_MAX_CHARS = int(
    os.environ.get("SPOKE_COMMAND_OVERLAY_RECALL_MAX_CHARS", "4000")
)
_COMMAND_OVERLAY_RECALL_MAX_LINES = int(
    os.environ.get("SPOKE_COMMAND_OVERLAY_RECALL_MAX_LINES", "80")
)


def _command_overlay_recall_preview(text: str) -> str:
    """Return a bounded user-visible recall body without altering model history."""
    text = text if isinstance(text, str) else str(text)
    max_chars = max(200, _COMMAND_OVERLAY_RECALL_MAX_CHARS)
    max_lines = max(8, _COMMAND_OVERLAY_RECALL_MAX_LINES)
    lines = text.splitlines(keepends=True)
    visible = text
    truncated = False

    if len(lines) > max_lines:
        visible = "".join(lines[-max_lines:])
        truncated = True

    if len(visible) > max_chars:
        visible = visible[-max_chars:]
        if "\n" in visible:
            visible = visible.split("\n", 1)[1]
        truncated = True

    if not truncated:
        return text

    visible = visible.lstrip("\n")
    omitted = max(0, len(text) - len(visible))
    return (
        "[showing recent assistant overlay history; "
        f"full transcript remains in command history; omitted ~{omitted} chars]\n\n"
        f"{visible}"
    )


def _url_host(url: str) -> str:
    """Extract host:port from a URL for display."""
    from urllib.parse import urlparse
    parsed = urlparse(url)
    return parsed.netloc or url


def _cloud_provider_label(provider: str) -> str:
    if provider == "openrouter":
        return "OpenRouter"
    return "Google Cloud"


def _default_cloud_url_for_provider(provider: str) -> str:
    if provider == "openrouter":
        return _DEFAULT_OPENROUTER_CLOUD_URL
    return _DEFAULT_CLOUD_URL


def _default_cloud_model_for_provider(provider: str) -> str:
    if provider == "openrouter":
        return _DEFAULT_OPENROUTER_CLOUD_MODEL
    return _DEFAULT_CLOUD_MODEL


def _ensure_edit_menu() -> None:
    """Install native Close and Edit shortcuts for Spoke windows/text fields.

    Agent-style apps (NSApplicationActivationPolicyAccessory) have no menu bar,
    so the standard key equivalents never reach NSTextField.  This installs an
    File and Edit menus once; subsequent calls are no-ops.
    """
    from AppKit import NSApp, NSMenu, NSMenuItem
    app = NSApp()
    if app is None:
        return
    main_menu = app.mainMenu()
    if main_menu is None:
        main_menu = NSMenu.new()
        app.setMainMenu_(main_menu)
    if not any(main_menu.itemAtIndex_(i).title() == "File"
               for i in range(main_menu.numberOfItems())):
        file_menu = NSMenu.alloc().initWithTitle_("File")
        close_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            "Close", "performClose:", "w",
        )
        close_item.setTarget_(None)
        file_menu.addItem_(close_item)
        file_item = NSMenuItem.new()
        file_item.setTitle_("File")
        file_item.setSubmenu_(file_menu)
        main_menu.addItem_(file_item)
    # Check if Edit menu already exists.
    for i in range(main_menu.numberOfItems()):
        if main_menu.itemAtIndex_(i).title() == "Edit":
            return
    edit_menu = NSMenu.alloc().initWithTitle_("Edit")
    for title, action, key in [
        ("Cut", "cut:", "x"),
        ("Copy", "copy:", "c"),
        ("Paste", "paste:", "v"),
        ("Select All", "selectAll:", "a"),
    ]:
        item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(
            title, action, key,
        )
        edit_menu.addItem_(item)
    edit_item = NSMenuItem.new()
    edit_item.setTitle_("Edit")
    edit_item.setSubmenu_(edit_menu)
    main_menu.addItem_(edit_item)
_CURATED_LOCAL_COMMAND_MODEL_IDS = [
    "lmstudio-community/Qwen3-4B-Instruct-2507-MLX-6bit",
    "mlx-community/Qwen3-4B-Thinking-2507-8bit",
    "lmstudio-community/Qwen2.5-Coder-7B-Instruct-MLX-4bit",
    "lmstudio-community/Qwen2.5-Coder-3B-Instruct-MLX-8bit",
    "alexgusevski/LFM2.5-1.2B-Nova-Function-Calling-mlx",
]

_TTS_MODELS = [
    ("mlx-community/Voxtral-4B-TTS-2603-mlx-4bit", "Voxtral 4B (4-bit)"),
    ("mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit", "Qwen3-TTS 1.7B CustomVoice (8-bit)"),
    ("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit", "Qwen3-TTS 0.6B CustomVoice (8-bit)"),
    ("mlx-community/VibeVoice-Realtime-0.5B-fp16", "VibeVoice 0.5B Realtime (fp16)"),
    ("mlx-community/Kokoro-82M-bf16", "Kokoro 82M (bf16)"),
    ("k2-fsa/OmniVoice", "OmniVoice"),
]

# ── Per-model voice presets ──────────────────────────────────────
# Each entry maps a model ID (lowercased) to a list of (voice_value, label)
# tuples.  The menu shows these as a choice picker.  Models not listed here
# fall back to the manual "Set TTS Voice…" text field.

_VOXTRAL_VOICES: list[tuple[str, str]] = [
    ("casual_female", "Casual Female"),
    ("casual_male", "Casual Male"),
    ("cheerful_female", "Cheerful Female"),
    ("neutral_female", "Neutral Female"),
    ("neutral_male", "Neutral Male"),
    ("fr_female", "French Female"),
    ("fr_male", "French Male"),
    ("es_female", "Spanish Female"),
    ("es_male", "Spanish Male"),
    ("de_female", "German Female"),
    ("de_male", "German Male"),
    ("it_female", "Italian Female"),
    ("it_male", "Italian Male"),
    ("pt_female", "Portuguese Female"),
    ("pt_male", "Portuguese Male"),
    ("nl_female", "Dutch Female"),
    ("nl_male", "Dutch Male"),
    ("ar_male", "Arabic Male"),
    ("hi_female", "Hindi Female"),
    ("hi_male", "Hindi Male"),
]

_KOKORO_VOICES: list[tuple[str, str]] = [
    ("af_heart", "Heart (American F)"),
    ("af_alloy", "Alloy (American F)"),
    ("af_aoede", "Aoede (American F)"),
    ("af_bella", "Bella (American F)"),
    ("af_jessica", "Jessica (American F)"),
    ("af_kore", "Kore (American F)"),
    ("af_nicole", "Nicole (American F)"),
    ("af_nova", "Nova (American F)"),
    ("af_river", "River (American F)"),
    ("af_sarah", "Sarah (American F)"),
    ("af_sky", "Sky (American F)"),
    ("am_adam", "Adam (American M)"),
    ("am_echo", "Echo (American M)"),
    ("am_eric", "Eric (American M)"),
    ("am_fenrir", "Fenrir (American M)"),
    ("am_liam", "Liam (American M)"),
    ("am_michael", "Michael (American M)"),
    ("am_onyx", "Onyx (American M)"),
    ("am_puck", "Puck (American M)"),
    ("bf_alice", "Alice (British F)"),
    ("bf_emma", "Emma (British F)"),
    ("bf_isabella", "Isabella (British F)"),
    ("bf_lily", "Lily (British F)"),
    ("bm_daniel", "Daniel (British M)"),
    ("bm_fable", "Fable (British M)"),
    ("bm_george", "George (British M)"),
    ("bm_lewis", "Lewis (British M)"),
    ("ff_siwis", "Siwis (French F)"),
    ("ef_dora", "Dora (Spanish F)"),
    ("em_alex", "Alex (Spanish M)"),
    ("hf_alpha", "Alpha (Hindi F)"),
    ("hf_beta", "Beta (Hindi F)"),
    ("hm_omega", "Omega (Hindi M)"),
    ("hm_psi", "Psi (Hindi M)"),
    ("if_sara", "Sara (Italian F)"),
    ("im_nicola", "Nicola (Italian M)"),
    ("jf_alpha", "Alpha (Japanese F)"),
    ("jm_kumo", "Kumo (Japanese M)"),
    ("pf_dora", "Dora (Portuguese F)"),
    ("pm_alex", "Alex (Portuguese M)"),
    ("zf_xiaobei", "Xiaobei (Chinese F)"),
    ("zf_xiaoni", "Xiaoni (Chinese F)"),
    ("zm_yunjian", "Yunjian (Chinese M)"),
    ("zm_yunxi", "Yunxi (Chinese M)"),
]

_VIBEVOICE_VOICES: list[tuple[str, str]] = [
    ("en-Emma_woman", "Emma (English F)"),
    ("en-Grace_woman", "Grace (English F)"),
    ("en-Carter_man", "Carter (English M)"),
    ("en-Davis_man", "Davis (English M)"),
    ("en-Frank_man", "Frank (English M)"),
    ("en-Mike_man", "Mike (English M)"),
    ("fr-Spk1_woman", "French F"),
    ("fr-Spk0_man", "French M"),
    ("de-Spk1_woman", "German F"),
    ("de-Spk0_man", "German M"),
    ("it-Spk0_woman", "Italian F"),
    ("it-Spk1_man", "Italian M"),
    ("sp-Spk0_woman", "Spanish F"),
    ("sp-Spk1_man", "Spanish M"),
    ("pt-Spk0_woman", "Portuguese F"),
    ("pt-Spk1_man", "Portuguese M"),
    ("nl-Spk1_woman", "Dutch F"),
    ("nl-Spk0_man", "Dutch M"),
    ("jp-Spk1_woman", "Japanese F"),
    ("jp-Spk0_man", "Japanese M"),
    ("kr-Spk0_woman", "Korean F"),
    ("kr-Spk1_man", "Korean M"),
    ("pl-Spk1_woman", "Polish F"),
    ("pl-Spk0_man", "Polish M"),
    ("in-Samuel_man", "Samuel (Hindi M)"),
]

_QWEN3_TTS_VOICES: list[tuple[str, str]] = [
    ("serena", "Serena"),
    ("vivian", "Vivian"),
    ("ryan", "Ryan"),
    ("aiden", "Aiden"),
    ("eric", "Eric"),
    ("dylan", "Dylan"),
    ("ono_anna", "Ono Anna"),
    ("sohee", "Sohee"),
    ("uncle_fu", "Uncle Fu"),
]

_OMNIVOICE_PROMPT_PRESETS: list[tuple[str, str]] = [
    ("", "Auto voice"),
    ("female, child", "Female, child"),
    ("male, high pitch, indian accent", "Male, high pitch, Indian"),
    ("female, elderly, british accent", "Female, elderly, British"),
    ("female, young adult, whisper", "Female, young adult, whisper"),
    ("male, middle-aged, very low pitch", "Male, middle-aged, very low pitch"),
    ("female, low pitch, british accent", "Female, low pitch, British"),
    ("male, british accent", "Male, British"),
    ("female, whisper, british accent", "Female whisper, British"),
    ("female, high pitch, american accent", "Female, high pitch, American"),
    ("male, low pitch, american accent", "Male, low pitch, American"),
]

# Model ID (lowercased) → voice presets.  Checked with str.contains so
# partial model IDs work (e.g. "voxtral" matches all Voxtral quants).
_MODEL_VOICE_PRESETS: list[tuple[str, list[tuple[str, str]]]] = [
    ("voxtral", _VOXTRAL_VOICES),
    ("kokoro", _KOKORO_VOICES),
    ("vibevoice", _VIBEVOICE_VOICES),
    ("qwen3-tts", _QWEN3_TTS_VOICES),
    ("omnivoice", _OMNIVOICE_PROMPT_PRESETS),
    ("gemini", GEMINI_VOICES),
]

_OMNIVOICE_PROMPT_LEXICON = {
    "Gender": ("female", "male"),
    "Age": ("child", "young adult", "middle-aged", "elderly"),
    "Pitch": ("very low pitch", "low pitch", "high pitch", "very high pitch"),
    "Style": ("whisper",),
    "English accent": ("american accent", "british accent", "indian accent"),
    "Chinese dialect examples": ("sichuan dialect", "shaanxi dialect"),
}


def _is_omnivoice_tts_model(model_id: str | None) -> bool:
    return isinstance(model_id, str) and model_id.strip().lower() == "k2-fsa/omnivoice"


def _voice_presets_for_model(model_id: str | None) -> list[tuple[str, str]] | None:
    """Return the voice presets for a model, or None if no presets exist."""
    if not model_id:
        return None
    lowered = model_id.lower()
    for key, presets in _MODEL_VOICE_PRESETS:
        if key in lowered:
            return presets
    return None


def _voice_choices_for_model(
    model_id: str | None, current_voice: str
) -> list[tuple[str, str, bool]] | None:
    """Build a choice list for the voice menu, or None if no presets exist."""
    presets = _voice_presets_for_model(model_id)
    if presets is None:
        return None
    choices = [(voice, label, True) for voice, label in presets]
    # If current voice isn't in presets, insert it as a custom entry
    if current_voice and all(voice != current_voice for voice, _label in presets):
        choices.insert(0, (current_voice, f"Custom: {current_voice}", True))
    choices.append(("configure_voice", "Set Custom Voice…", True))
    return choices


def _voice_preset_label(model_id: str | None, voice: str) -> str:
    """Return a human label for the current voice, falling back to the raw value."""
    presets = _voice_presets_for_model(model_id)
    if presets:
        for preset_voice, label in presets:
            if voice == preset_voice:
                return label
    return voice or "(not set)"


def _omnivoice_prompt_lexicon_text() -> str:
    parts = []
    for heading, values in _OMNIVOICE_PROMPT_LEXICON.items():
        parts.append(f"{heading}: {', '.join(values)}")
    return (
        "Combine OmniVoice prompt keywords with commas.\n\n"
        + "\n".join(parts)
        + "\n\nExamples: female, low pitch, british accent; "
        "male, middle-aged, very low pitch; female, young adult, whisper."
    )

_NOT_CAPTURED = object()  # sentinel for _pre_paste_clipboard
_PROCESS_LAUNCH_ID = os.environ.get("SPOKE_LAUNCH_ID") or f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
os.environ["SPOKE_LAUNCH_ID"] = _PROCESS_LAUNCH_ID


def _runtime_phase_path() -> Path:
    return Path(
        os.environ.get(
            "SPOKE_RUNTIME_PHASE_PATH",
            str(Path.home() / "Library" / "Logs" / "spoke-last-phase.json"),
        )
    ).expanduser()


def _flush_logging_handlers() -> None:
    for handler in logging.getLogger().handlers:
        try:
            handler.flush()
        except Exception:
            pass


# ── AVCaptureDevice mic permission helpers ─────────────────────
# These check/request microphone permission via the macOS AVFoundation API
# without allocating any PortAudio buffers.  Under memory pressure, PortAudio
# can fail to open a stream even though mic permission is already granted.
# Using AVCaptureDevice avoids that failure mode entirely.
#
# AVAuthorizationStatus values:
#   0 = notDetermined, 1 = restricted, 2 = denied, 3 = authorized

def _get_av_auth_status() -> int:
    """Return AVCaptureDevice.authorizationStatus(for: .audio) as an int."""
    try:
        from AVFoundation import AVCaptureDevice, AVMediaTypeAudio
        return int(AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeAudio))
    except Exception:
        logger.debug("AVCaptureDevice import failed — falling back to unknown", exc_info=True)
        return -1  # unknown / unavailable


def _request_av_mic_access() -> bool:
    """Block until the user grants or denies mic access. Returns True if granted."""
    try:
        from AVFoundation import AVCaptureDevice, AVMediaTypeAudio
        import threading
        result = threading.Event()
        granted_box: list[bool] = [False]

        def handler(granted: bool) -> None:
            granted_box[0] = granted
            result.set()

        AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            AVMediaTypeAudio, handler
        )
        result.wait(timeout=60)
        return granted_box[0]
    except Exception:
        logger.debug("AVCaptureDevice.requestAccess failed", exc_info=True)
        return False


def _record_runtime_phase(phase: str, **details) -> None:
    cwd = os.getcwd()
    payload = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "phase": phase,
        "launch_id": _PROCESS_LAUNCH_ID,
        "parent_launch_id": os.environ.get("SPOKE_PARENT_LAUNCH_ID"),
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "cwd": cwd,
        "python": sys.executable,
        "thread": threading.current_thread().name,
    }
    phase_details = {key: value for key, value in details.items() if value is not None}
    launch_target = current_launch_target(Path(cwd))
    if launch_target is not None:
        phase_details.setdefault("launch_target_id", launch_target["id"])
        phase_details.setdefault("launch_target_label", launch_target["label"])
    payload.update(phase_details)

    try:
        path = _runtime_phase_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(
            f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
        )
        tmp_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        logger.exception("Failed to write runtime phase snapshot")

    detail_text = ", ".join(f"{key}={value!r}" for key, value in phase_details.items())
    if detail_text:
        logger.info("Runtime phase: %s (%s)", phase, detail_text)
    else:
        logger.info("Runtime phase: %s", phase)
    _flush_logging_handlers()


def _install_crash_diagnostics() -> None:
    try:
        faulthandler.enable(all_threads=True)
    except Exception:
        logger.warning("Failed to enable faulthandler", exc_info=True)

    previous_sys_excepthook = sys.excepthook

    def _sys_excepthook(exc_type, exc, tb):
        _record_runtime_phase(
            "exception.uncaught",
            exception_type=getattr(exc_type, "__name__", str(exc_type)),
            exception=str(exc),
            traceback="".join(traceback.format_exception(exc_type, exc, tb)),
        )
        previous_sys_excepthook(exc_type, exc, tb)

    sys.excepthook = _sys_excepthook

    previous_threading_excepthook = getattr(threading, "excepthook", None)

    def _threading_excepthook(args):
        _record_runtime_phase(
            "exception.thread",
            exception_type=getattr(args.exc_type, "__name__", str(args.exc_type)),
            exception=str(args.exc_value),
            thread_name=getattr(args.thread, "name", None),
            traceback="".join(
                traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)
            ),
        )
        if previous_threading_excepthook is not None:
            previous_threading_excepthook(args)

    if previous_threading_excepthook is not None:
        threading.excepthook = _threading_excepthook


def _get_ram_gb() -> float:
    """Return system RAM in GB via sysctl."""
    import subprocess
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        return int(out.strip()) / (1024 ** 3)
    except Exception:
        return 0.0


_MIN_RAM_GB_FOR_V3_TURBO = 16.0
_MIN_RAM_GB_FOR_UNCAPPED_RECORDING = 16.0
_LOW_RAM_RECORDING_CAP_SECS = 20.0


def _max_record_secs_for_ram(ram_gb: float) -> float | None:
    """Return the recording cap for local inference on this RAM tier."""
    if ram_gb < _MIN_RAM_GB_FOR_UNCAPPED_RECORDING:
        return _LOW_RAM_RECORDING_CAP_SECS
    return None


def _iter_local_command_model_ids(model_dir: Path) -> list[str]:
    """Return a curated list of installed MLX model ids from a local model directory."""
    if not model_dir.is_dir():
        return []

    discovered: set[str] = set()
    for child in sorted(model_dir.iterdir(), key=lambda path: path.name.lower()):
        if not child.is_dir():
            continue
        child_entries = sorted(child.iterdir(), key=lambda path: path.name.lower())
        if _is_local_command_model_leaf(child):
            discovered.add(child.name)
            continue
        for grandchild in child_entries:
            if _is_local_command_model_leaf(grandchild):
                discovered.add(f"{child.name}/{grandchild.name}")
    return [
        model_id
        for model_id in _CURATED_LOCAL_COMMAND_MODEL_IDS
        if model_id in discovered
    ]


def _bootstrap_local_command_model_id(
    *,
    persisted_model: str | None,
    env_model: str | None,
    model_dir: Path,
) -> str:
    persisted = (persisted_model or "").strip() or None
    env = (env_model or "").strip() or None
    local_model_ids = _iter_local_command_model_ids(model_dir)
    if persisted and local_model_ids and persisted in local_model_ids:
        return persisted
    if env:
        return env
    if persisted:
        return persisted
    return _DEFAULT_COMMAND_MODEL


def _reconcile_local_command_model_id(
    *,
    current_model: str | None,
    persisted_model: str | None,
    relaunch_model: str | None,
    env_model: str | None,
    options: list[tuple[str, str, bool]],
) -> str | None:
    """Prefer a valid persisted local model after startup seeds real options."""
    option_ids = {model_id for model_id, _label, _selected in options if model_id}
    if not option_ids:
        return current_model

    relaunch = (relaunch_model or "").strip() or None
    persisted = (persisted_model or "").strip() or None
    env = (env_model or "").strip() or None
    current = (current_model or "").strip() or None

    if relaunch and relaunch in option_ids:
        return relaunch
    if persisted and persisted in option_ids:
        return persisted
    if env and env in option_ids:
        return env
    if current and current in option_ids:
        return current
    return current_model


def _is_local_command_model_leaf(model_path: Path) -> bool:
    """Return True when a leaf directory looks like an installed MLX model."""
    if not model_path.is_dir():
        return False

    file_names = {
        entry.name
        for entry in model_path.iterdir()
        if entry.is_file()
    }
    if "config.json" not in file_names or "tokenizer.json" not in file_names:
        return False
    if "model.safetensors" in file_names or "model.safetensors.index.json" in file_names:
        return True
    return any(name.endswith(".safetensors") for name in file_names)
# Recording cap: let 16GB+ local boxes that can run v3 turbo record freely.
# Keep the 20s cap only for smaller local machines. No cap in sidecar mode.
_RAM_GB = _get_ram_gb()
_MAX_RECORD_SECS: float | None = _max_record_secs_for_ram(_RAM_GB)


@dataclass
class TrayEntry:
    """A tray entry with minimal ownership/provenance metadata."""

    text: str
    owner: str = "user"
    acknowledged: bool = True
    kind: str = "tray"
    metadata: dict[str, object] = field(default_factory=dict)
    coordination_surface_id: str = ""

    def __eq__(self, other):
        if isinstance(other, TrayEntry):
            return (
                self.text == other.text
                and self.owner == other.owner
                and self.acknowledged == other.acknowledged
                and self.kind == other.kind
                and self.metadata == other.metadata
            )
        if isinstance(other, str):
            return self.text == other
        return NotImplemented

    @property
    def display_owner(self) -> str:
        if self.owner == "assistant" and not self.acknowledged:
            return "assistant"
        if self.owner == "directive":
            return "directive"
        return "user"


@dataclass
class PendingDictationDelivery:
    """One accepted dictation carried independently to a terminal disposition."""

    delivery_id: str
    text: str
    switcher_generation: int
    lane: str
    token: int
    switcher_intent: bool = False
    status_text: str = "Pasted!"
    state: str = "grace"
    grace_timer: object | None = None
    history: dict | None = None


def _string_or_none(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _directive_identity_metadata(handle: str | None, identity_id: str | None) -> dict[str, str | None]:
    return {"handle": handle, "id": identity_id}


def _directive_inbox_payload_rows(payload) -> list:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        if payload.get("schema") != "epistaxis.directive_inbox_spool.v1":
            raise ValueError("directive inbox JSON must be a list of entries or spool envelope")
        rows = payload.get("rows")
        if not isinstance(rows, list):
            raise ValueError("directive inbox spool envelope rows must be a list")
        return rows
    raise ValueError("directive inbox JSON must be a list of entries or spool envelope")


def directive_inbox_json_to_tray_entries(inbox_json: str) -> list[TrayEntry]:
    """Convert canonical directive inbox rows or spool envelopes to stack pressure.

    This is a pure consumer: it parses already-resolved inbox JSON and never
    shells out to Epistaxis or treats the resulting TrayEntry as mutation
    authority.
    """
    try:
        payload = json.loads(inbox_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"directive inbox JSON is invalid: {exc}") from exc
    rows = _directive_inbox_payload_rows(payload)

    entries: list[TrayEntry] = []
    for raw_entry in rows:
        if not isinstance(raw_entry, dict):
            raise ValueError("directive inbox JSON entries must be objects")
        source = raw_entry.get("source") or {}
        if not isinstance(source, dict):
            raise ValueError("directive inbox entry source must be an object")

        source_handle = (
            _string_or_none(source.get("diaulos"))
            or _string_or_none(source.get("sign"))
            or "unknown source"
        )
        target_handle = (
            _string_or_none(raw_entry.get("target_diaulos"))
            or _string_or_none(raw_entry.get("target_path"))
            or "unknown target"
        )
        source_id = _string_or_none(source.get("diaulos_id"))
        target_id = _string_or_none(raw_entry.get("target_diaulos_id"))
        intent_class = _string_or_none(raw_entry.get("intent_class")) or "directive"
        delivery_state = _string_or_none(raw_entry.get("delivery_state")) or "unknown"
        disposition_state = _string_or_none(raw_entry.get("disposition_state")) or "pending"
        if disposition_state != "pending":
            continue
        directive_path = _string_or_none(raw_entry.get("path")) or "unknown directive"
        authority_basis = _string_or_none(raw_entry.get("authority_basis")) or "unspecified authority"
        required_rereads = raw_entry.get("required_rereads") or []
        if not isinstance(required_rereads, list):
            raise ValueError("directive inbox entry required_rereads must be a list")
        rereads = [_string_or_none(item) for item in required_rereads]
        rereads = [item for item in rereads if item]

        reread_lines = "\n".join(f"- {item}" for item in rereads) or "- none recorded"
        text = "\n".join(
            [
                f"{source_handle} -> {target_handle}",
                f"Intent: {intent_class}",
                f"Disposition: {disposition_state}",
                f"Delivery: {delivery_state}",
                f"Authority: {authority_basis}",
                f"Directive: {directive_path}",
                "Required rereads:",
                reread_lines,
            ]
        )

        entries.append(
            TrayEntry(
                text=text,
                owner="directive",
                acknowledged=False,
                kind="directive_inbox_pressure",
                metadata={
                    "path": directive_path,
                    "source": _directive_identity_metadata(source_handle, source_id),
                    "target": _directive_identity_metadata(target_handle, target_id),
                    "intent_class": intent_class,
                    "authority_basis": authority_basis,
                    "required_rereads": rereads,
                    "delivery_state": delivery_state,
                    "disposition_state": disposition_state,
                    "packet_exists": bool(raw_entry.get("packet_exists")),
                    "supersedes": _string_or_none(raw_entry.get("supersedes")),
                },
            )
        )
    return entries


class SegmentAccumulator:
    """Thread-safe accumulator for opportunistic segment transcriptions.

    During recording, silence-bounded audio segments are dispatched to a remote
    transcription backend as they arrive.  Results are stored in order so that
    on release the final transcription only needs to cover the tail audio since
    the last segment boundary.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._results: list[str] = []  # transcription text per segment, in order
        self._pending: int = 0  # segments dispatched but not yet returned
        self._done = threading.Event()
        self._done.set()  # nothing pending initially

    def dispatch(self, wav_bytes: bytes, client: object) -> None:
        """Transcribe *wav_bytes* on a background thread and store the result."""
        with self._lock:
            idx = len(self._results)
            self._results.append("")  # placeholder
            self._pending += 1
            self._done.clear()

        def _work():
            try:
                text = client.transcribe(wav_bytes)
            except Exception:
                logger.exception("Segment %d transcription failed", idx)
                text = ""
            with self._lock:
                self._results[idx] = text
                self._pending -= 1
                if self._pending <= 0:
                    self._done.set()

        t = threading.Thread(target=_work, daemon=True)
        t.start()

    def wait(self, timeout: float = 10.0) -> bool:
        """Block until all pending segments are transcribed."""
        return self._done.wait(timeout=timeout)

    @property
    def text(self) -> str:
        """Concatenated transcription of all completed segments."""
        with self._lock:
            parts = [r for r in self._results if r]
        return " ".join(parts)

    @property
    def count(self) -> int:
        """Number of segments dispatched (completed + pending)."""
        with self._lock:
            return len(self._results)

    @property
    def has_results(self) -> bool:
        with self._lock:
            return any(self._results)

    def reset(self) -> None:
        with self._lock:
            self._results.clear()
            self._pending = 0
            self._done.set()


class SpokeAppDelegate(NSObject):
    """Main application delegate — wires input → capture → transcribe → inject."""

    def init(self):
        self = objc.super(SpokeAppDelegate, self).init()
        if self is None:
            return None

        whisper_url = os.environ.get("SPOKE_WHISPER_URL", "")
        hold_ms_raw = os.environ.get("SPOKE_HOLD_MS", "200")
        try:
            hold_ms = int(hold_ms_raw)
        except ValueError:
            logger.error("SPOKE_HOLD_MS must be an integer, got %r", hold_ms_raw)
            print(
                f"ERROR: SPOKE_HOLD_MS must be an integer, got {hold_ms_raw!r}.\n"
                "  Example: SPOKE_HOLD_MS=400 uv run spoke",
                file=sys.stderr,
            )
            sys.exit(1)

        if hold_ms <= 0:
            logger.error("SPOKE_HOLD_MS must be > 0, got %d", hold_ms)
            print(
                f"ERROR: SPOKE_HOLD_MS must be > 0, got {hold_ms}.\n"
                "  Example: SPOKE_HOLD_MS=400 uv run spoke",
                file=sys.stderr,
            )
            sys.exit(1)

        # Whisper backend configuration — shared URL/key pool.
        self._whisper_sidecar_url = (
            self._load_preference("whisper_sidecar_url")
            or os.environ.get("SPOKE_WHISPER_URL", "")
            or _DEFAULT_WHISPER_SIDECAR_URL
        )
        self._whisper_cloud_url = (
            self._load_preference("whisper_cloud_url")
            or _DEFAULT_WHISPER_CLOUD_URL
        )
        self._whisper_cloud_api_key = (
            self._load_preference("whisper_cloud_api_key") or ""
        )
        self._whisper_cloud_model = (
            self._load_preference("whisper_cloud_model")
            or _DEFAULT_WHISPER_CLOUD_MODEL
        )
        # If sidecar URL came from env but not yet saved, adopt it.
        if whisper_url and not self._load_preference("whisper_sidecar_url"):
            self._whisper_sidecar_url = whisper_url

        # Per-role backend selection: preview (partials) and transcription (finals).
        default_backend = "sidecar" if whisper_url else "local"
        self._whisper_backend = (
            os.environ.get("SPOKE_TRANSCRIPTION_BACKEND", "").strip()
            or self._load_preference("whisper_backend")
            or default_backend
        )
        self._preview_backend = (
            os.environ.get("SPOKE_PREVIEW_BACKEND", "").strip()
            or self._load_preference("preview_backend")
            or self._whisper_backend
        )

        # Resolve local-only choices before binding the final endpoint.
        self._preview_model_id, self._transcription_model_id = self._resolve_model_ids()

        # Resolve effective URL + API key for each role.
        transcription_url, transcription_api_key = self._resolve_whisper_endpoint(
            self._whisper_backend
        )
        preview_url, preview_api_key = self._resolve_whisper_endpoint(
            self._preview_backend
        )
        self._whisper_url = transcription_url
        self._whisper_api_key = transcription_api_key
        self._preview_url = preview_url
        self._preview_api_key = preview_api_key

        # Cloud backend uses its own model ID for each role.
        if self._whisper_backend == "cloud":
            self._transcription_model_id = self._whisper_cloud_model
        if self._preview_backend == "cloud":
            self._preview_model_id = self._whisper_cloud_model
        self._client_cache: dict[tuple[str, str], object] = {}
        self._optical_shell_metrics = OpticalShellMetrics()
        self._capture = AudioCapture(metrics=self._optical_shell_metrics)
        self._capture.warmup()
        self._audio_spool = AudioSpool.from_env()
        self._history_trace = threading.local()
        self._recording_history = None
        self._monitor_windows = {}
        self._active_popup = None
        self._history_model = self._load_preference("retranscription_route") or {
            "backend": self._whisper_backend, "model": self._transcription_model_id,
        }
        self._asr_recovery_client = WhisperKitRecoveryClient()
        self._local_mode = not bool(transcription_url) and not bool(preview_url)
        (
            self._local_whisper_decode_timeout,
            self._local_whisper_eager_eval,
        ) = self._resolve_local_whisper_settings()
        self._client = self._get_client(
            transcription_url, self._transcription_model_id, transcription_api_key,
        )
        self._preview_client = self._get_client(
            preview_url,
            self._preview_model_id,
            preview_api_key,
            timeout=_DEFAULT_PREVIEW_REMOTE_TIMEOUT_S,
        )
        self._detector = SpacebarHoldDetector.alloc().initWithHoldStart_holdEnd_holdMs_(
            self._on_hold_start,
            self._on_hold_end,
            hold_ms,
        )
        # Wire tray callbacks on the detector
        self._detector._on_shift_tap = self._on_tray_shift_tap
        self._detector._on_shift_tap_during_hold = self._on_tray_navigate_up
        self._detector._on_shift_tap_idle = self._on_audio_shift_tap
        self._detector._on_tray_deck_switch = self._tray_switch_deck
        self._detector._on_diaulos_switcher_toggle = self._toggle_diaulos_switcher
        # Bare Enter should belong to the foreground app; tray actions stay
        # on explicit space-rooted gestures instead of ambient key capture.
        self._detector._on_enter_pressed = None
        self._detector._on_tray_delete = self._on_tray_delete_gesture
        self._detector._on_cancel_spring_start = self._on_cancel_spring_start
        self._detector._on_cancel_spring_release = self._on_cancel_spring_release
        self._detector._on_enter_during_waiting = self._toggle_command_overlay
        self._detector._on_recording_history_toggle = self._toggle_recording_history
        self._detector._on_fleet_monitor_toggle = self._toggle_fleet_monitor
        self._detector._on_greenroom_monitor_toggle = self._toggle_greenroom_monitor
        self._detector._monitor_is_key = self._monitor_window_is_key
        self._detector._monitor_context = self._monitor_key_context
        self._detector._on_monitor_space = self._monitor_space
        self._detector._on_monitor_navigate = self._monitor_navigate
        self._detector._on_approval_enter_pressed = self._on_approval_enter_pressed
        self._detector._on_approval_delete_pressed = self._on_approval_delete_pressed
        self._detector._on_double_tap_shift = None
        self._menubar: MenuBarIcon | None = None
        self._glow: GlowOverlay | None = None
        self._overlay: TranscriptionOverlay | None = None
        self._overlay_compositor_registry = None
        self._diaulos_switcher = None
        self._transcribing = False
        self._transcription_token = 0
        self._parallel_insert_token = 0
        self._cancel_spring_active = False
        self._cancel_spring_start = 0.0
        self._preview_active = False
        self._preview_thread: threading.Thread | None = None
        self._preview_done = threading.Event()
        self._preview_done.set()
        self._preview_session_token = 0
        self._local_inference_lock = threading.Lock()
        self._inference_control = InferenceControl()
        self._record_start_time: float = 0.0
        self._cap_fired = False
        self._last_preview_text = ""
        self._models_ready = False
        self._warm_error: Exception | None = None
        self._warmup_in_flight = False
        self._hold_rejected_during_warmup = False
        self._mic_probe_in_flight = False
        self._mic_ready = False  # True once mic probe succeeds at least once
        self._handsfree_auto_enable_retry_count = 0

        # Command pathway — always enabled, but can persist a sidecar URL.
        self._command_backend = None
        self._command_cloud_provider = self._load_cloud_provider_preference()
        self._command_sidecar_url = self._load_command_sidecar_url_preference()
        self._command_url = None
        command_backend, command_url = self._resolve_command_backend()
        if command_url:
            self._command_backend = command_backend
            self._command_url = command_url
            relaunch_command_model = (
                os.environ.pop("SPOKE_RELAUNCH_COMMAND_MODEL", "").strip() or None
            )
            if command_backend == "sidecar":
                self._command_sidecar_url = command_url
            cloud_api_key = None
            if command_backend == "cloud":
                self._command_cloud_provider = self._load_cloud_provider_preference()
                self._command_model_id = (
                    self._load_cloud_model_preference(self._command_cloud_provider)
                    or self._load_command_model_preference()
                    or _default_cloud_model_for_provider(self._command_cloud_provider)
                )
                cloud_api_key = self._resolve_command_cloud_api_key(
                    command_url,
                    self._command_cloud_provider,
                )
            else:
                env_command_model = os.environ.get("SPOKE_COMMAND_MODEL")
                persisted_command_model = self._load_command_model_preference()
                local_model_dir = Path(
                    os.environ.get("SPOKE_COMMAND_MODEL_DIR", str(_DEFAULT_COMMAND_MODEL_DIR))
                ).expanduser()
                self._command_model_id = _bootstrap_local_command_model_id(
                    persisted_model=persisted_command_model,
                    env_model=relaunch_command_model or env_command_model,
                    model_dir=local_model_dir,
                )
            client_kwargs = {
                "base_url": command_url,
                "model": self._command_model_id,
            }
            if cloud_api_key:
                client_kwargs["api_key"] = cloud_api_key
            self._command_client = CommandClient(**client_kwargs)
            self._command_server_unreachable = False
            # Thinking narrator sidecar
            if ThinkingNarrator.is_enabled():
                self._narrator = ThinkingNarrator(
                    on_summary=lambda s: self.performSelectorOnMainThread_withObject_waitUntilDone_(
                        "narratorSummary:", {"summary": s}, False
                    ),
                    on_thinking_collapsed=lambda s: self.performSelectorOnMainThread_withObject_waitUntilDone_(
                        "narratorCollapsed:", {"text": s}, False
                    ),
                )
            else:
                self._narrator = None
            search_subagent_tools = get_search_subagent_tool_schemas()
            allowed_search_tool_names = {
                tool["function"]["name"] for tool in search_subagent_tools
            }

            def _execute_search_subagent_tool(
                name: str,
                arguments: dict[str, Any],
                **_: Any,
            ) -> str:
                if name not in allowed_search_tool_names:
                    return json.dumps(
                        {"error": f"Tool not allowed for search subagent: {name}"}
                    )
                return execute_tool(name=name, arguments=arguments)

            self._subagent_manager = SubagentManager(
                search_runner=lambda prompt, cancel_check: run_search_subagent_query(
                    prompt,
                    base_url=command_url,
                    model=self._command_model_id,
                    tools=search_subagent_tools,
                    tool_executor=_execute_search_subagent_tool,
                    api_key=cloud_api_key or None,
                    cancel_check=cancel_check,
                )
            )
            # Converge: per-turn attractor carver (same model, OMLX batch parallel)
            self._turn_carver = TurnCarver(
                base_url=command_url,
                api_key=cloud_api_key or None,
                model=self._command_model_id,
            )
            self._command_model_options = self._seed_command_model_options(
                self._command_model_id
            )
            if command_backend == "local" and self._command_model_options:
                reconciled_command_model_id = _reconcile_local_command_model_id(
                    current_model=self._command_model_id,
                    persisted_model=persisted_command_model,
                    relaunch_model=relaunch_command_model,
                    env_model=env_command_model,
                    options=self._command_model_options,
                )
                if reconciled_command_model_id != self._command_model_id:
                    logger.info(
                        "Reconciling local assistant model after seeding options: %s -> %s",
                        self._command_model_id,
                        reconciled_command_model_id,
                    )
                    self._command_model_id = reconciled_command_model_id
                    if self._command_client is not None:
                        self._command_client._model = reconciled_command_model_id
                    self._sync_turn_carver_model(reconciled_command_model_id)
                    self._command_model_options = [
                        (model_id, label, model_id == reconciled_command_model_id)
                        for model_id, label, _selected in self._command_model_options
                    ]
            self._command_models_refresh_in_flight = False
            self._command_overlay: TranscriptionOverlay | None = None
            self._scene_cache = SceneCaptureCache(max_captures=10)
            self._tool_schemas = get_tool_schemas()
            logger.info(
                "Command pathway enabled: backend=%s url=%s model=%s",
                command_backend,
                command_url,
                self._command_model_id,
            )
        else:
            self._command_url = None
            self._command_client = None
            self._narrator = None
            self._turn_carver = None
            self._command_backend = None
            self._command_cloud_provider = self._load_cloud_provider_preference()
            self._command_url = None
            self._command_model_id = None
            self._command_model_options = []
            self._command_models_refresh_in_flight = False
            self._command_server_unreachable = False
            self._command_overlay = None
            self._scene_cache = None
            self._tool_schemas = None
            self._subagent_manager = None

        # Heartbeat — zombie sweep runs before us, this starts the writer.
        self._heartbeat = HeartbeatManager()
        self._heartbeat.set_context(
            launch_target=os.environ.get("SPOKE_LAUNCH_TARGET_ID"),
            worktree=os.getcwd(),
        )
        self._heartbeat.set_evict_callback(self._evict_model)
        self._heartbeat_timer = None

        # TTS autoplay — initialized if a voice is configured via preferences or env.
        # Preference-based model override takes priority over env var.
        tts_model_pref = self._load_preferences().get("tts_model")
        if tts_model_pref:
            os.environ["SPOKE_TTS_MODEL"] = tts_model_pref
        self._tts_backend = self._load_preference("tts_backend") or "local"
        self._tts_sidecar_url = (
            self._load_preference("tts_sidecar_url") or _DEFAULT_TTS_SIDECAR_URL
        )
        self._tts_client = self._build_tts_client()
        self._tts_server_unreachable = False
        self._command_tool_used_tts = False
        if self._tts_client is not None:
            if isinstance(self._tts_client, CloudTTSClient):
                backend_label = "cloud"
            elif isinstance(self._tts_client, RemoteTTSClient):
                backend_label = "sidecar"
            else:
                backend_label = "local"
            logger.info("TTS enabled: backend=%s voice=%s", backend_label, self._tts_client._voice)

        # Tray state — speech-native stacked clipboard
        self._tray_stack: list[TrayEntry | str] = []
        self._tray_index: int = 0
        self._tray_active: bool = False
        self._tray_deck: str = _TRAY_DECK_TEXT
        self._tray_tool_result: dict | None = None
        # Typed coordination surface stack (new backing store, coexists during migration)
        self._surface_registry = build_default_registry()
        self._coordination_stack = CoordinationStack(registry=self._surface_registry)

        # Recovery mode state (implementation detail of tray)
        # _NOT_CAPTURED sentinel distinguishes "not captured yet" from
        # "captured but clipboard was empty (None)".
        self._pre_paste_clipboard: list[tuple[str, bytes]] | None | object = _NOT_CAPTURED
        self._pending_dictation_deliveries: dict[str, PendingDictationDelivery] = {}
        self._dictation_paste_in_flight = False
        self._recovery_saved_clipboard: list[tuple[str, bytes]] | None = None
        self._recovery_text: str | None = None
        self._recovery_clipboard_state: str = "idle"
        self._recovery_pending_insert = None
        self._recovery_pending_retry_insert = None
        self._recovery_hold_active: bool = False
        self._pending_command_approval_active: bool = False
        self._pending_command_approval_request: dict | None = None

        if self._local_mode and _MAX_RECORD_SECS is not None:
            logger.info(
                "RAM %.0fGB < %.0fGB — recording capped at %.0fs to avoid Metal crashes",
                _RAM_GB,
                _MIN_RAM_GB_FOR_UNCAPPED_RECORDING,
                _MAX_RECORD_SECS,
            )

        # Hands-free continuous dictation controller
        self._handsfree = HandsFreeController(self)
        self._handsfree.on_state_change = self._on_handsfree_state_change

        return self

    # ── NSApplication delegate ──────────────────────────────

    def applicationDidFinishLaunching_(self, notification) -> None:
        _record_runtime_phase(
            "app.did_finish_launching",
            local_mode=self._local_mode,
            preview_model=self._preview_model_id,
            transcription_model=self._transcription_model_id,
            command_model=self._command_model_id,
            tts_enabled=self._tts_client is not None,
        )
        _ensure_edit_menu()
        self._menubar = MenuBarIcon.alloc().initWithQuitCallback_selectModelCallback_(
            self._quit, self._handle_model_menu_action
        )
        self._menubar._on_recording_history = self._show_recording_history
        self._menubar._on_fleet_monitor = self._toggle_fleet_monitor
        self._menubar._on_greenroom_monitor = self._toggle_greenroom_monitor
        self._menubar._on_teleporter = self._toggle_diaulos_switcher
        self._menubar.setup()

        try:
            from AppKit import NSUserNotificationCenter
            from Foundation import NSBundle

            bundle = NSBundle.mainBundle()
            if not bundle.bundleIdentifier():
                # The worktree launcher runs Python outside Spoke.app's bundle.
                bundle.infoDictionary()["CFBundleIdentifier"] = "com.noahlyons.spoke"
            self._greenroom_notification_center = NSUserNotificationCenter.defaultUserNotificationCenter()
            if self._greenroom_notification_center is None:
                raise RuntimeError("macOS did not provide a notification center")
            self._greenroom_notification_center.setDelegate_(self)
            self._greenroom_ping_server = GreenroomPingServer(self._receive_greenroom_ping)
            self._greenroom_ping_server.start()
        except (AttributeError, ImportError, OSError, RuntimeError) as exc:
            logger.warning("Greenroom notification listener unavailable: %s", exc)
            self._greenroom_notification_center = None
            self._greenroom_ping_server = None

        if not hasattr(self, "_optical_shell_metrics"):
            self._optical_shell_metrics = OpticalShellMetrics()

        self._glow = GlowOverlay.alloc().initWithScreen_(
            None, metrics=self._optical_shell_metrics
        )
        self._glow.setup()

        from .fullscreen_compositor import OverlayCompositorRegistry
        self._overlay_compositor_registry = OverlayCompositorRegistry()

        self._overlay = TranscriptionOverlay.alloc().initWithScreen_(None)
        self._overlay.setup()
        self._overlay.set_compositor_registry(self._overlay_compositor_registry)
        self._maybe_show_operator_ping_token_smoke()

        # Command output overlay — separate surface for command responses
        if self._command_client is not None:
            from .command_overlay import CommandOverlay
            self._command_overlay = CommandOverlay.alloc().initWithScreen_(
                None, metrics=self._optical_shell_metrics
            )
            self._command_overlay.setup()
            self._command_overlay.set_compositor_registry(self._overlay_compositor_registry)
            self._command_overlay._on_cancel_spring_threshold = self._on_cancel_spring_threshold
            self._refresh_command_model_options_async()

        from .preview_warp_hud import PreviewWarpHUD
        self._preview_warp_hud = PreviewWarpHUD.alloc().initWithOverlay_(self._overlay)
        self._preview_warp_hud.restore_visibility()
        self._menubar._on_toggle_preview_warp = self._preview_warp_hud.toggle
        if getattr(self, "_command_overlay", None) is not None:
            from .seam_pucker_hud import SeamPuckerHUD
            self._seam_pucker_hud = SeamPuckerHUD.alloc().initWithOverlay_(
                self._command_overlay
            )
            self._seam_pucker_hud.restore_visibility()
            self._menubar._on_toggle_seam_pucker = self._seam_pucker_hud.toggle

        self._perceptasia_throughglass = None
        self._menubar._on_toggle_perceptasia_throughglass = (
            self._toggle_perceptasia_throughglass
        )

        # Hands-free mode — expose the toggle when a wakeword backend is configured
        if handsfree_env_ready():
            self._menubar._on_toggle_handsfree = self._toggle_handsfree
        self._menubar.refresh_menu()

        # Iron Giant: install event tap and probe mic in parallel.
        # The event tap (spacebar interception) only needs Accessibility permission,
        # not mic access.  Under memory pressure the mic probe can fail even though
        # the system has already granted mic permission, which previously blocked
        # the entire app.  Now the spacebar works immediately and mic readiness is
        # tracked independently.
        self._menubar.set_status_text("Starting up…")
        self._setup_event_tap()
        self._prepare_diaulos_switcher()
        self._request_mic_permission()

    def _receive_greenroom_ping(self, payload: dict[str, str]) -> None:
        from Foundation import NSMutableDictionary

        # Native scheduling does not propagate presentation exceptions to this thread.
        request = NSMutableDictionary.dictionaryWithDictionary_(
            {"payload": payload, "status": "pending"}
        )
        self.performSelectorOnMainThread_withObject_waitUntilDone_(
            "showGreenroomPing:", request, True
        )
        if request["status"] != "delivered":
            raise RuntimeError(request.get("error", "Greenroom notification presentation did not complete"))

    def showGreenroomPing_(self, request) -> None:
        try:
            from AppKit import NSUserNotification

            payload = request["payload"]
            notification = NSUserNotification.alloc().init()
            notification.setTitle_("GPU Greenroom smoke needs you")
            body = f"Job {payload['job_id']} | {payload['agent_id']}"
            if payload["reason"]:
                body += f" - {payload['reason']}"
            notification.setInformativeText_(body)
            notification.setUserInfo_({"kind": "greenroom-ping", **({'url': payload['url']} if 'url' in payload else {})})
            self._greenroom_notification_center.deliverNotification_(notification)
        except Exception as error:
            request["error"] = str(error)
            request["status"] = "failed"
        else:
            request["status"] = "delivered"

    def userNotificationCenter_didActivateNotification_(self, center, notification) -> None:
        from AppKit import NSWorkspace
        from Foundation import NSURL

        url = greenroom_url_for_notification(notification.userInfo())
        if url is not None:
            NSWorkspace.sharedWorkspace().openURL_(NSURL.URLWithString_(url))

    def userNotificationCenter_shouldPresentNotification_(self, center, notification) -> bool:
        return True

    def applicationWillTerminate_(self, notification) -> None:
        server = getattr(self, "_greenroom_ping_server", None)
        if server is not None:
            server.close()

    def _request_mic_permission(self) -> None:
        """Check mic permission via AVCaptureDevice (no PortAudio allocation).

        Under memory pressure, PortAudio can fail to open a stream even when
        mic permission is already granted.  This probe uses the macOS
        AVFoundation API which requires zero buffer allocation — it just asks
        the OS whether the app has permission.  PortAudio stream opening is
        deferred to first actual recording (capture.start()).
        """
        if self._mic_probe_in_flight:
            return
        self._mic_probe_in_flight = True
        _record_runtime_phase("mic_probe.start")
        threading.Thread(
            target=self._probe_mic_permission, daemon=True, name="mic-probe"
        ).start()

    def _probe_mic_permission(self) -> None:
        """Background-thread mic probe — uses AVCaptureDevice, no PortAudio."""
        status = _get_av_auth_status()

        if status == 3:  # authorized
            logger.info("Microphone access granted (AVCaptureDevice)")
            _record_runtime_phase("mic_probe.granted")
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "micPermissionGranted:", None, False
            )
        elif status == 0:  # not determined — need to trigger the system prompt
            logger.info("Mic permission not yet determined — requesting")
            _record_runtime_phase("mic_probe.requesting")
            granted = _request_av_mic_access()
            if granted:
                logger.info("Microphone access granted after prompt")
                _record_runtime_phase("mic_probe.granted_after_prompt")
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "micPermissionGranted:", None, False
                )
            else:
                logger.warning("Mic permission denied by user")
                _record_runtime_phase("mic_probe.denied_by_user")
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "micPermissionDenied:", None, False
                )
        elif status in (1, 2):  # restricted or denied
            logger.warning("Mic permission denied (status=%d)", status)
            _record_runtime_phase("mic_probe.denied", status=status)
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "micPermissionDenied:", None, False
            )
        else:  # -1 or unknown — AVFoundation unavailable, fall back to sd.rec
            logger.warning("AVCaptureDevice unavailable — falling back to PortAudio probe")
            self._probe_mic_permission_portaudio_fallback()

    def _probe_mic_permission_portaudio_fallback(self) -> None:
        """Legacy PortAudio-based probe, used only if AVFoundation is unavailable."""
        import sounddevice as sd
        try:
            sd.rec(1600, samplerate=16000, channels=1, dtype='float32', blocking=True)
            logger.info("Microphone access granted (PortAudio fallback)")
            _record_runtime_phase("mic_probe.granted_portaudio_fallback")
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "micPermissionGranted:", None, False
            )
        except Exception as exc:
            msg = str(exc).lower()
            if any(m in msg for m in ("permission", "not permitted", "access denied")):
                _record_runtime_phase("mic_probe.denied_portaudio_fallback")
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "micPermissionDenied:", None, False
                )
            else:
                logger.warning("PortAudio fallback probe failed", exc_info=True)
                _record_runtime_phase("mic_probe.failed_portaudio_fallback", error=str(exc))
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "micProbeFailed:", None, False
                )

    def micPermissionGranted_(self, _sender) -> None:
        """Main-thread callback after mic probe succeeds."""
        self._mic_probe_in_flight = False
        self._mic_ready = True
        if self._menubar is not None and self._models_ready:
            self._menubar.set_status_text("Ready — hold spacebar")
        self._maybe_auto_enable_handsfree()
        self._schedule_handsfree_auto_enable_retry()

    def micPermissionDenied_(self, _sender) -> None:
        """Main-thread callback after mic probe fails — schedule retry."""
        from Foundation import NSTimer
        self._mic_probe_in_flight = False
        if self._menubar is not None:
            self._menubar.set_status_text("Mic: grant access, then wait…")
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            2.0, self, "retryMicPermission:", None, False
        )

    def micProbeFailed_(self, _sender) -> None:
        """Main-thread callback after a non-permission mic probe failure."""
        from Foundation import NSTimer
        self._mic_probe_in_flight = False
        if self._menubar is not None:
            self._menubar.set_status_text("Mic unavailable — retrying…")
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            2.0, self, "retryMicPermission:", None, False
        )

    def retryMicPermission_(self, timer) -> None:
        """Retry mic access check — dispatches to background thread."""
        if self._mic_probe_in_flight:
            return
        self._mic_probe_in_flight = True
        threading.Thread(
            target=self._probe_mic_permission, daemon=True, name="mic-probe-retry"
        ).start()

    def _setup_event_tap(self) -> None:
        """Install the event tap after permissions are confirmed."""
        if not self._detector.install():
            self._show_accessibility_alert()
            self._menubar.set_status_text("Grant accessibility, then wait…")
            # Retry every 2 seconds
            from Foundation import NSTimer
            NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                2.0, self, "retryEventTap:", None, False
            )
            return

        self._complete_event_tap_startup()

    def _complete_event_tap_startup(self) -> None:
        self._hold_rejected_during_warmup = False
        self._models_ready = False
        self._warm_error = None
        if not self._warmup_in_flight:
            self._warmup_in_flight = True
            threading.Thread(
                target=self._prepare_clients_in_background,
                daemon=True,
                name="client-warmup",
            ).start()
        try:
            self._refresh_startup_status()
        except Exception:
            logger.exception(
                "Startup status update failed; continuing client warmup"
            )

    def _prepare_clients_in_background(self) -> None:
        _record_runtime_phase("client_warmup.start")
        try:
            self._prepare_clients()
        except Exception as exc:
            self._warm_error = exc
            logger.exception("Model preparation failed")
            _record_runtime_phase("client_warmup.failed", error=str(exc))
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "clientWarmupFailed:", None, False
            )
            return

        _record_runtime_phase("client_warmup.succeeded")
        self.performSelectorOnMainThread_withObject_waitUntilDone_(
            "clientWarmupSucceeded:", None, False
        )

    def clientWarmupSucceeded_(self, _sender) -> None:
        self._warmup_in_flight = False
        self._models_ready = True
        self._warm_error = None
        logger.info("spoke ready — hold spacebar to record")
        _record_runtime_phase("app.ready")
        if self._mic_ready:
            self._menubar.set_status_text("Ready — hold spacebar")
        else:
            self._menubar.set_status_text("Models ready — mic unavailable, retrying…")
        self._hide_startup_status()
        self._maybe_show_operator_ping_token_smoke()
        self._maybe_show_diaulos_card_smoke()
        self._maybe_show_perceptasia_throughglass_smoke()

        # Warn if cloud preview is active — each partial is a paid API call.
        if getattr(self, "_preview_backend", "local") == "cloud":
            overlay = getattr(self, "_overlay", None)
            if overlay is not None:
                overlay.flash_notice(
                    "Cloud preview active\n"
                    "Partials sent every 3 seconds — each is a charged API call.",
                    hold=4.0,
                    fade=2.0,
                )

        # Register loaded models with the heartbeat manager.
        self._register_loaded_models()
        self._start_heartbeat_timer()
        self._maybe_auto_enable_handsfree()
        self._schedule_handsfree_auto_enable_retry()

        # Keep TTS lazy. Startup-time local TTS warmup can monopolize the same
        # MLX lock transcription uses, which starves preview/final text on
        # OmniVoice surfaces until the TTS model finishes loading.

    def clientWarmupFailed_(self, _sender) -> None:
        self._warmup_in_flight = False
        self._models_ready = False
        exc = self._warm_error or RuntimeError("Model warmup failed")
        self._refresh_startup_status()
        self._show_model_load_alert(exc)

    # ── Hands-free mode ────────────────────────────────────────

    def _handsfree_default_on_requested(self) -> bool:
        value = os.environ.get("SPOKE_HANDSFREE_DEFAULT_ON", "").strip().lower()
        return value in {"1", "true", "yes", "on"}

    def _maybe_auto_enable_handsfree(self) -> None:
        if not self._handsfree_default_on_requested():
            return
        if not handsfree_env_ready():
            logger.info("Hands-free default-on requested, but wakeword env is not ready")
            return
        if not getattr(self, "_models_ready", False) or not getattr(self, "_mic_ready", False):
            logger.info(
                "Hands-free default-on still waiting for readiness "
                "(models_ready=%s mic_ready=%s)",
                getattr(self, "_models_ready", False),
                getattr(self, "_mic_ready", False),
            )
            return
        hf = getattr(self, "_handsfree", None)
        if hf is None or hf.is_active:
            if hf is not None and hf.is_active:
                self._handsfree_auto_enable_retry_count = 0
            return
        logger.info("Auto-enabling hands-free after startup readiness")
        hf.enable()
        if hf.is_active:
            self._handsfree_auto_enable_retry_count = 0

    def _schedule_handsfree_auto_enable_retry(self, delay_s: float = 1.0) -> None:
        if not self._handsfree_default_on_requested():
            return
        if not handsfree_env_ready():
            return
        hf = getattr(self, "_handsfree", None)
        if hf is None or hf.is_active:
            return
        retry_count = getattr(self, "_handsfree_auto_enable_retry_count", 0)
        if retry_count >= 3:
            return
        self._handsfree_auto_enable_retry_count = retry_count + 1
        logger.info(
            "Scheduling hands-free auto-enable retry %d in %.1fs",
            self._handsfree_auto_enable_retry_count,
            delay_s,
        )
        from Foundation import NSTimer

        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            delay_s, self, "retryAutoEnableHandsfree:", None, False
        )

    def retryAutoEnableHandsfree_(self, timer) -> None:
        self._maybe_auto_enable_handsfree()
        hf = getattr(self, "_handsfree", None)
        if (
            self._handsfree_default_on_requested()
            and handsfree_env_ready()
            and hf is not None
            and not hf.is_active
            and getattr(self, "_models_ready", False)
            and getattr(self, "_mic_ready", False)
        ):
            self._schedule_handsfree_auto_enable_retry()

    def _toggle_handsfree(self) -> None:
        """Menu/manual toggle for hands-free mode."""
        hf = self._handsfree
        if hf.is_active:
            hf.disable(reason="menu/manual toggle")
        else:
            hf.enable()

    def handleWakeWord_(self, payload: dict) -> None:
        """Main-thread selector called by HandsFreeController on wake word detection."""
        role = payload.get("role", "")
        self._handsfree.handle_wake_word(role)

    def handsFreeInject_(self, payload: dict) -> None:
        """Main-thread selector: inject hands-free transcription at cursor."""
        text = payload.get("text", "")
        dest = payload.get("dest", "cursor")
        if not text:
            return

        # Check for voice commands (only for cursor-destined segments)
        if dest == "cursor":
            cmd = match_voice_command(text)
            if cmd is not None:
                action, value = cmd
                logger.info("Hands-free voice command: %r → %s(%r)", text, action, value)
                if action == "keystroke":
                    self._synthesize_keystroke(value)
                elif action == "chord":
                    self._synthesize_chord(value)
                elif action == "tray_enter":
                    self._handsfree_tray_enter()
                elif action == "tray_insert":
                    self._handsfree_tray_insert()
                else:
                    inject_text_raw(value)
                return

        # Route based on destination
        if dest == "tray":
            logger.info("Hands-free → tray: %r", text)
            self._add_tray_entry(text, owner="handsfree", activate=False)
            return

        # Normal text — append trailing space for continuous flow.
        # Use inject_text_raw to skip per-segment clipboard save/restore;
        # the HandsFreeController saves clipboard once at dictation start.
        logger.info("Hands-free inject: %r", text)
        inject_text_raw(text + " ")

    _KEYSTROKE_MAP = {
        "return": 36,
        "tab": 48,
        "escape": 53,
        "delete": 51,
        "space": 49,
    }

    def _synthesize_keystroke(self, key_name: str) -> None:
        """Synthesize a bare keystroke (no modifiers)."""
        from Quartz import CGEventCreateKeyboardEvent, CGEventPost, kCGHIDEventTap
        keycode = self._KEYSTROKE_MAP.get(key_name)
        if keycode is None:
            logger.warning("Unknown keystroke: %s", key_name)
            return
        down = CGEventCreateKeyboardEvent(None, keycode, True)
        up = CGEventCreateKeyboardEvent(None, keycode, False)
        CGEventPost(kCGHIDEventTap, down)
        CGEventPost(kCGHIDEventTap, up)
        logger.info("Synthesized keystroke: %s (keycode %d)", key_name, keycode)

    _CHORD_KEYCODE_MAP = {
        "[": 33,
        "]": 30,
    }

    def _synthesize_chord(self, chord: str) -> None:
        """Synthesize a modifier+key chord like 'cmd+shift+['."""
        from Quartz import (
            CGEventCreateKeyboardEvent, CGEventPost, CGEventSetFlags,
            kCGEventFlagMaskCommand, kCGEventFlagMaskShift, kCGHIDEventTap,
        )
        parts = chord.lower().split("+")
        key = parts[-1]
        mods = set(parts[:-1])

        keycode = self._CHORD_KEYCODE_MAP.get(key) or self._KEYSTROKE_MAP.get(key)
        if keycode is None:
            logger.warning("Unknown chord key: %s", key)
            return

        flags = 0
        if "cmd" in mods:
            flags |= kCGEventFlagMaskCommand
        if "shift" in mods:
            flags |= kCGEventFlagMaskShift

        down = CGEventCreateKeyboardEvent(None, keycode, True)
        CGEventSetFlags(down, flags)
        up = CGEventCreateKeyboardEvent(None, keycode, False)
        CGEventSetFlags(up, 0)
        CGEventPost(kCGHIDEventTap, down)
        CGEventPost(kCGHIDEventTap, up)
        logger.info("Synthesized chord: %s (keycode %d, flags %d)", chord, keycode, flags)

    def _handsfree_tray_enter(self) -> None:
        """Voice command: route the next spoken segment to the tray."""
        hf = getattr(self, "_handsfree", None)
        if hf is None:
            return
        logger.info("Hands-free: next segment → tray")
        hf.route_next_segment("tray")

    def _handsfree_tray_insert(self) -> None:
        """Voice command: insert the current tray entry at cursor."""
        if not getattr(self, "_tray_stack", None):
            logger.info("Hands-free: no tray entries to insert")
            return
        # Insert the most recent tray entry
        entry = self._tray_stack[-1]
        text = entry if isinstance(entry, str) else getattr(entry, "text", str(entry))
        if text:
            logger.info("Hands-free: inserting tray entry: %r", text)
            inject_text(text + " ")

    def _on_handsfree_state_change(self, state: HandsFreeState) -> None:
        """Update UI when hands-free state changes."""
        self._update_history_capture_controls()
        if self._menubar is None:
            return

        if (
            getattr(self, "_manual_hold_active", False)
            and state in (HandsFreeState.DORMANT, HandsFreeState.LISTENING)
        ):
            return

        if state == HandsFreeState.DORMANT:
            self._menubar.set_status_text("Ready — hold spacebar")
            self._menubar.set_recording(False)
            if self._glow is not None:
                self._glow.hide()
        elif state == HandsFreeState.LISTENING:
            self._menubar.set_status_text("Listening for wake word…")
            self._menubar.set_recording(False)
            if self._glow is not None:
                self._glow.hide()
        elif state == HandsFreeState.DICTATING:
            self._menubar.set_status_text("Hands-free — dictating…")
            self._menubar.set_recording(True)
            if self._glow is not None:
                self._glow.show()
                self._recording_glow_failed = False

    def handsFreeCaptureStarted_(self, completion) -> None:
        controller, future = completion
        if controller is getattr(self, "_handsfree", None):
            controller.capture_started(future)

    def _suspend_handsfree_for_hold(self) -> None:
        """Temporarily clear hands-free audio streams before a manual hold."""
        self._handsfree_resume_state_for_hold = None
        self._handsfree_paused_for_hold = False
        hf = getattr(self, "_handsfree", None)
        if hf is None:
            return

        state = getattr(hf, "state", None)
        if state == HandsFreeState.LISTENING:
            logger.info("Suspending wake-word listener for spacebar hold")
            hf.disable(reason="manual hold suspend")
            self._handsfree_resume_state_for_hold = HandsFreeState.LISTENING
            return

        if getattr(hf, "is_dictating", False):
            logger.info("Pausing hands-free for spacebar hold")
            hf._stop_dictation_capture()
            hf._set_state(HandsFreeState.LISTENING)
            self._handsfree_paused_for_hold = True
            self._handsfree_resume_state_for_hold = HandsFreeState.DICTATING

    def _suspend_handsfree_for_hold_async(self) -> None:
        """Clear wake-word listening without blocking first paint/capture start."""
        self._handsfree_resume_state_for_hold = None
        self._handsfree_paused_for_hold = False
        hf = getattr(self, "_handsfree", None)
        if hf is None:
            return

        state = getattr(hf, "state", None)
        if state == HandsFreeState.LISTENING:
            self._handsfree_resume_state_for_hold = HandsFreeState.LISTENING

            def disable_wakeword() -> None:
                logger.info("Suspending wake-word listener for spacebar hold")
                hf.disable(reason="manual hold suspend")
                if not getattr(self, "_manual_hold_active", False):
                    self._resume_handsfree_after_hold()

            threading.Thread(target=disable_wakeword, daemon=True).start()
            return

        if getattr(hf, "is_dictating", False):
            self._suspend_handsfree_for_hold()

    def _resume_handsfree_after_hold(self) -> bool:
        """Restore hands-free after a manual hold completes."""
        state = getattr(self, "_handsfree_resume_state_for_hold", None)
        hf = getattr(self, "_handsfree", None)
        self._handsfree_resume_state_for_hold = None
        self._handsfree_paused_for_hold = False
        if state is None or hf is None:
            return False

        if state == HandsFreeState.LISTENING:
            logger.info("Restoring wake-word listener after spacebar hold")
            hf.enable()
            return True

        if state == HandsFreeState.DICTATING:
            logger.info("Resuming hands-free dictation after spacebar hold")
            hf._start_dictating()
            return True

        return False

    def _warm_tts_in_background(self) -> None:
        tts = getattr(self, "_tts_client", None)
        if tts is None:
            return
        try:
            _record_runtime_phase("tts_warmup.start")
            tts.warm()
            _record_runtime_phase("tts_warmup.started")
        except Exception:
            _record_runtime_phase("tts_warmup.failed")
            logger.exception("TTS warmup failed")

    def _show_startup_status(self, text: str) -> None:
        overlay = getattr(self, "_overlay", None)
        if overlay is None:
            return
        overlay.show()
        overlay.set_text(text)

    def _hide_startup_status(self) -> None:
        overlay = getattr(self, "_overlay", None)
        if overlay is None:
            return
        overlay.hide()

    def _ensure_perceptasia_throughglass(self):
        graft = getattr(self, "_perceptasia_throughglass", None)
        if graft is not None:
            return graft
        registry = getattr(self, "_overlay_compositor_registry", None)
        if registry is None:
            logger.warning("Perceptasia Throughglass requested before compositor registry")
            menubar = getattr(self, "_menubar", None)
            if menubar is not None:
                menubar.set_status_text("Perceptasia Throughglass unavailable")
            return None
        from .perceptasia_throughglass import PerceptasiaThroughglassGraft

        graft = (
            PerceptasiaThroughglassGraft.alloc().initWithCompositorRegistry_(registry)
        )
        set_visibility_callback = getattr(graft, "set_visibility_callback", None)
        if callable(set_visibility_callback):
            set_visibility_callback(self._set_perceptasia_throughglass_display_status)
        self._perceptasia_throughglass = graft
        return graft

    def _set_perceptasia_throughglass_display_status(self, visible: bool) -> None:
        menubar = getattr(self, "_menubar", None)
        if menubar is None:
            return
        menubar.set_status_text(
            "Perceptasia Throughglass"
            if bool(visible)
            else "Perceptasia Throughglass hidden"
        )

    def _park_perceptasia_throughglass_for_command_overlay(self) -> None:
        timer = getattr(self, "_perceptasia_throughglass_restore_timer", None)
        if timer is not None:
            try:
                timer.invalidate()
            except Exception:
                logger.debug("Perceptasia Throughglass restore timer invalidate failed", exc_info=True)
            self._perceptasia_throughglass_restore_timer = None
        graft = getattr(self, "_perceptasia_throughglass", None)
        if graft is None:
            return
        try:
            visible = bool(graft.isVisible())
        except Exception:
            logger.exception("Perceptasia Throughglass visibility check failed before assistant park")
            visible = False
        try:
            has_live_carrier = bool(graft.has_live_carrier())
        except Exception:
            logger.exception("Perceptasia Throughglass carrier check failed before assistant park")
            has_live_carrier = False
        if not visible and not has_live_carrier:
            return
        try:
            park = getattr(graft, "park_for_assistant_overlay", None)
            parked = bool(park()) if callable(park) else False
        except Exception:
            logger.exception("Perceptasia Throughglass assistant park failed")
            parked = False
        if parked:
            self._perceptasia_throughglass_parked_for_command_overlay = True
            menubar = getattr(self, "_menubar", None)
            if menubar is not None:
                menubar.set_status_text("Perceptasia Throughglass parked")

    def _schedule_perceptasia_throughglass_restore_after_command_overlay(
        self, delay: float = _THROUGHGLASS_ASSISTANT_RESTORE_DELAY_S
    ) -> None:
        timer = getattr(self, "_perceptasia_throughglass_restore_timer", None)
        if timer is not None:
            try:
                timer.invalidate()
            except Exception:
                logger.debug("Perceptasia Throughglass restore timer invalidate failed", exc_info=True)
            self._perceptasia_throughglass_restore_timer = None
        if not bool(getattr(self, "_perceptasia_throughglass_parked_for_command_overlay", False)):
            return
        if delay <= 0:
            self.restorePerceptasiaThroughglassAfterCommandOverlay_(None)
            return
        self._perceptasia_throughglass_restore_timer = (
            NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                delay,
                self,
                "restorePerceptasiaThroughglassAfterCommandOverlay:",
                None,
                False,
            )
        )

    def _command_overlay_still_owns_screen_for_throughglass(self) -> bool:
        overlay = getattr(self, "_command_overlay", None)
        if overlay is None:
            return False

        def explicit_attr(name: str, default=None):
            namespace = getattr(overlay, "__dict__", None)
            if namespace is not None:
                return namespace.get(name, default)
            return getattr(overlay, name, default)

        if explicit_attr("_fade_timer") is not None and explicit_attr("_fade_direction", 0) == -1:
            return True
        if explicit_attr("_cancel_timer_anim") is not None:
            return True
        if (
            explicit_attr("_materialization_timer") is not None
            and explicit_attr("_materialization_direction", 1) < 0
        ):
            return True
        if bool(explicit_attr("_visible", False)):
            return True
        if explicit_attr("_fullscreen_compositor") is not None:
            return True
        return False

    def restorePerceptasiaThroughglassAfterCommandOverlay_(self, timer) -> None:
        self._perceptasia_throughglass_restore_timer = None
        if not bool(getattr(self, "_perceptasia_throughglass_parked_for_command_overlay", False)):
            return
        if self._command_overlay_still_owns_screen_for_throughglass():
            self._schedule_perceptasia_throughglass_restore_after_command_overlay(
                _THROUGHGLASS_ASSISTANT_RESTORE_POLL_S
            )
            return
        self._perceptasia_throughglass_parked_for_command_overlay = False
        graft = getattr(self, "_perceptasia_throughglass", None)
        if graft is None:
            return
        try:
            restore = getattr(graft, "restore_after_assistant_overlay", None)
            shown = bool(restore()) if callable(restore) else bool(graft.show())
        except Exception:
            logger.exception("Perceptasia Throughglass assistant restore failed")
            shown = False
        if shown:
            menubar = getattr(self, "_menubar", None)
            if menubar is not None:
                menubar.set_status_text("Perceptasia Throughglass")

    def _show_command_overlay(self, **kwargs) -> None:
        overlay = getattr(self, "_command_overlay", None)
        if overlay is None:
            return
        overlay.show(**kwargs)

    def _dismiss_command_overlay(self) -> None:
        overlay = getattr(self, "_command_overlay", None)
        if overlay is None:
            return
        overlay.cancel_dismiss()

    def _toggle_perceptasia_throughglass(self) -> None:
        graft = self._ensure_perceptasia_throughglass()
        if graft is None:
            return
        try:
            visible = bool(graft.isVisible())
        except Exception:
            visible = False
        menubar = getattr(self, "_menubar", None)
        if visible:
            self._perceptasia_throughglass_parked_for_command_overlay = False
            graft.hide()
            if menubar is not None:
                menubar.set_status_text("Perceptasia Throughglass hidden")
            return
        shown = bool(graft.show())
        if menubar is not None:
            menubar.set_status_text(
                "Perceptasia Throughglass"
                if shown
                else "Perceptasia Throughglass waiting"
            )

    def _maybe_show_perceptasia_throughglass_smoke(self) -> bool:
        flag = os.environ.get("SPOKE_PERCEPTASIA_THROUGHGLASS_SMOKE", "")
        if flag.strip().lower() not in {"1", "true", "yes", "on"}:
            return False
        graft = self._ensure_perceptasia_throughglass()
        if graft is None:
            return False
        shown = bool(graft.show())
        menubar = getattr(self, "_menubar", None)
        if menubar is not None:
            menubar.set_status_text(
                "Perceptasia Throughglass"
                if shown
                else "Perceptasia Throughglass waiting"
            )
        return shown

    def _refresh_startup_status(self) -> None:
        if getattr(self, "_warm_error", None) is not None:
            self._show_startup_status(
                "Model load failed.\nChoose another model from the menu."
            )
            if self._menubar is not None:
                self._menubar.set_status_text(
                    "Model load failed — choose another model"
                )
            return

        self._show_startup_status(
            "Loading models...\nFirst launch may download selected models."
        )
        if self._menubar is not None:
            self._menubar.set_status_text("Loading models…")

    def retryEventTap_(self, timer) -> None:
        """Retry event tap installation."""
        if self._detector.install():
            self._complete_event_tap_startup()
        else:
            from Foundation import NSTimer
            NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                2.0, self, "retryEventTap:", None, False
            )

    # ── hold callbacks (called on main thread) ──────────────

    def _on_cancel_spring_start(self) -> None:
        """Called from the event tap when enter goes down while space is
        held and the command overlay is active.  Activates the cancel
        spring if generation is in progress."""
        if not self._transcribing:
            return
        if getattr(self, '_cancel_spring_active', False):
            return  # already winding — ignore key repeat
        logger.info("Cancel spring activated (enter added to hold during active generation)")
        self._cancel_spring_active = True
        self._cancel_spring_start = time.monotonic()
        self._detector.cancel_spring_active = True  # capture gesture in input tap
        overlay = self._command_overlay
        if overlay is not None:
            overlay.set_cancel_spring(1.0)
        else:
            logger.warning("Cancel spring: no command overlay available")

    def _on_cancel_spring_threshold(self) -> None:
        """Called from the overlay pulse tick when the spring crosses the
        cancel threshold.  Fires immediately — no waiting for key release."""
        if not getattr(self, '_cancel_spring_active', False):
            return
        logger.info(
            "Cancel spring threshold crossed — cancelling generation (token %d)",
            self._transcription_token,
        )
        self._cancel_spring_active = False
        self._detector.cancel_spring_active = False
        self._transcription_token += 1
        self._transcribing = False
        if self._menubar is not None:
            self._menubar.set_status_text("Cancelled")

    def _on_cancel_spring_release(self) -> None:
        """Called from the event tap when either key is released while
        the cancel spring is active.  If the threshold already fired,
        this is a no-op (just clean up).  If released early, snap back."""
        if not getattr(self, '_cancel_spring_active', False):
            return
        # Threshold already fired — just clean up state
        self._cancel_spring_active = False
        self._detector.cancel_spring_active = False
        elapsed = time.monotonic() - self._cancel_spring_start
        logger.info(
            "Cancel spring released at %.0fms — below threshold, snapping back",
            elapsed * 1000,
        )
        # Snap back visually (the overlay ease-out handles the animation)
        if self._command_overlay is not None:
            self._command_overlay.set_cancel_spring(0.0)

    def _on_hold_start(self) -> None:
        if not getattr(self, "_models_ready", True):
            logger.warning("Hold started before models were ready — ignoring")
            self._hold_rejected_during_warmup = True
            self._refresh_startup_status()
            return
        if not getattr(self, "_mic_ready", False):
            logger.warning("Hold started but mic not yet available — ignoring")
            if self._menubar is not None:
                self._menubar.set_status_text("Mic unavailable — retrying…")
            return
        # AppKit can deliver a duplicate hold-start while the original hold is
        # still recording.  Starting capture again would clear the live frame
        # buffer before the matching release can finalize it.
        if getattr(self, "_manual_hold_active", False):
            logger.warning(
                "Duplicate hold start while recording — preserving active capture"
            )
            return
        # If TTS is playing from a tool call, cancel the playback but
        # don't invalidate the stream token — let the remaining tool batch
        # finish so subsequent read_aloud calls still execute.
        tts = getattr(self, "_tts_client", None)
        tts_playing = tts is not None and (
            getattr(tts, "_playback_active", False)
            or getattr(tts, "_stream", None) is not None
        )
        # ── Cancel spring: space+enter hold during active generation ──
        # If the spring was already activated by the enter-during-hold
        # callback, don't cancel the stream or start recording.
        if getattr(self, '_cancel_spring_active', False):
            logger.info("Hold timer fired while cancel spring active — suppressing recording")
            return

        # Don't cancel immediately — start the visual spring wind-up.
        # The cancel fires on release if the spring is past threshold.
        enter_held = getattr(self._detector, '_enter_held', False) is True
        if self._transcribing and enter_held and not tts_playing:
            logger.info("Space+enter hold during active generation — starting cancel spring")
            self._cancel_spring_active = True
            self._cancel_spring_start = time.monotonic()
            self._detector.cancel_spring_active = True
            command_overlay = getattr(self, "_command_overlay", None)
            if command_overlay is not None:
                command_overlay.set_cancel_spring(1.0)
            return  # don't start recording

        if self._transcribing and tts_playing:
            logger.info("Hold during TTS playback — cancelling audio, keeping stream alive")
            tts.cancel()
            # Fall through to start recording (generation continues)
        # Keep the detector flag aligned with the overlay's real visible state.
        command_overlay = getattr(self, "_command_overlay", None)
        overlay_visible = (
            command_overlay is not None
            and getattr(command_overlay, "_visible", False)
        )
        self._detector.command_overlay_active = overlay_visible
        logger.info("command_overlay_active -> %s (hold start)", overlay_visible)
        if overlay_visible:
            self._set_command_overlay_recording_load_shed(True)
        # Note: if command overlay is visible but finished, leave it up.
        # It will be dismissed if the user says nothing (empty recording)
        # or replaced if they send a new command.

        # Tray intercept: shift+space from tray = navigation, plain space = record.
        self._recovery_pending_retry_insert = None
        if getattr(self, "_tray_active", False):
            shift_at_press = getattr(self._detector, '_shift_at_press', False)
            logger.info("Tray hold: shift_at_press=%s, shift_latched=%s",
                         shift_at_press, getattr(self._detector, '_shift_latched', 'N/A'))
            if shift_at_press or getattr(self._detector, '_shift_latched', False):
                # Shift+space hold during tray = navigation gesture, not recording.
                # Wait for release to route through _on_hold_end as navigate up.
                self._recovery_hold_active = True
                logger.info("Hold started during tray with shift — waiting for release (navigate)")
                return
            # Plain spacebar hold during tray = dismiss tray, start recording
            logger.info("Hold started during tray — dismissing tray, starting new recording")
            self._dismiss_tray()
            # Fall through to start recording
        elif getattr(self, "_recovery_text", None) is not None:
            self._recovery_hold_active = True
            logger.info("Hold started during recovery — waiting for release")
            return
        self._recovery_hold_active = False

        shift_at_press = getattr(self._detector, '_shift_at_press', False)
        logger.info(
            "Hold started — recording (shift_at_press=%s tray_active=%s recovery_active=%s recovery_hold_active=%s overlay_visible=%s)",
            shift_at_press,
            getattr(self, "_tray_active", False),
            getattr(self, "_recovery_text", None) is not None,
            getattr(self, "_recovery_hold_active", False),
            getattr(self._overlay, "_visible", False) if self._overlay is not None else False,
        )
        onset_started = time.perf_counter()
        # Manual holds take precedence over any live hands-free audio path.
        self._manual_hold_active = True
        self._manual_hold_switcher_generation = (
            self._diaulos_switcher_presentation_generation()
        )
        switcher = getattr(self, "_diaulos_switcher", None)
        self._manual_hold_switcher_intent = bool(
            switcher is not None and switcher.accepts_dictation()
        )
        if self._menubar is not None:
            self._menubar.set_recording(False)
            self._menubar.set_status_text("Starting microphone...")
        # Set up opportunistic segment transcription for remote backends.
        # Each silence-bounded segment is dispatched to the final client as it
        # arrives, so that on release we only need to transcribe the tail.
        self._segment_accumulator = SegmentAccumulator()
        self._vad_active_for_hold = vad_enabled()
        use_segments = (
            self._vad_active_for_hold
            and getattr(self, "_whisper_backend", "local") in ("sidecar", "cloud")
        )
        if not self._vad_active_for_hold:
            logger.info(
                "VAD disabled: capturing one raw full buffer with no "
                "silence-bounded segment acceleration"
            )
        segment_cb = None
        if use_segments:
            def segment_cb(wav_bytes: bytes):
                self._segment_accumulator.dispatch(wav_bytes, self._client)

        self._manual_capture_start_generation = getattr(self, "_manual_capture_start_generation", 0) + 1
        start_generation = self._manual_capture_start_generation
        self._manual_capture_start_pending = True
        self._manual_capture_start_failed = False
        self._update_history_capture_controls()
        self._record_start_time = time.monotonic()
        self._manual_capture_owned = False
        capture_request_started = time.perf_counter()
        startup = {"generation": start_generation, "capture_request_status": "submitted"}
        try:
            def on_vad_state(is_speech: bool):
                if self._menubar is not None:
                    self.performSelectorOnMainThread_withObject_waitUntilDone_(
                        "updateVadState:", is_speech, False
                    )
            vad_state_cb = on_vad_state if use_segments else None
            if getattr(getattr(self, "_handsfree", None), "is_dictating", False):
                self._suspend_handsfree_for_hold_async()
            future = self._capture.start_async(
                amplitude_callback=self._on_amplitude,
                vad_state_callback=vad_state_cb,
                segment_callback=segment_cb,
            )
            self._manual_capture_owned = True
        except Exception as exc:
            startup["capture_request_status"] = "failed"
            future = Future()
            future.set_exception(exc)
        capture_requested = time.perf_counter()
        startup["preparation_ms"] = (capture_request_started - onset_started) * 1000.0
        startup["capture_request_ms"] = (capture_requested - capture_request_started) * 1000.0

        # Native open can progress while optional graphics perform their setup.
        startup["glow_status"] = "not_requested"
        self._recording_glow_failed = False
        if self._glow is not None:
            try:
                self._glow.show()
                startup["glow_status"] = "completed"
            except Exception:
                self._recording_glow_failed = True
                startup["glow_status"] = "failed"
                logger.exception("Recording glow unavailable; continuing capture startup handling")
                self._hide_recording_glow()
        glow_shown = time.perf_counter()
        startup["glow_ms"] = (glow_shown - capture_requested) * 1000.0
        startup["overlay_status"] = "not_requested"
        if self._overlay is not None:
            try:
                if self._glow is not None:
                    self._overlay.set_brightness(
                        getattr(self._glow, "_brightness", 0.0),
                        immediate=True,
                    )
                self._overlay.show()
                pill_timing = getattr(self._overlay, "_last_show_timing", None)
                if isinstance(pill_timing, dict):
                    startup["pill"] = dict(pill_timing)
                self._overlay.set_text("Starting microphone - not recording yet")
                self._refresh_operator_ping_tokens_from_configured_event_log(
                    update_status=False,
                    summon_stack_body=False,
                )
                startup["overlay_status"] = "completed"
            except Exception:
                startup["overlay_status"] = "failed"
                logger.exception("Recording pill unavailable; continuing capture startup handling")
        feedback_shown = time.perf_counter()
        startup["overlay_ms"] = (feedback_shown - glow_shown) * 1000.0
        startup["total_ms"] = (feedback_shown - onset_started) * 1000.0
        future.add_done_callback(lambda completed:
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "manualCaptureStarted:", (start_generation, completed), False))
        logger.info("Hold startup timing %s", startup)

    def _hide_recording_glow(self) -> None:
        try:
            if self._glow is not None:
                self._glow.hide()
        except Exception:
            logger.exception("Recording glow cleanup failed; continuing audio finalization")

    def manualCaptureStarted_(self, completion) -> None:
        start_generation, future = completion
        if (start_generation != getattr(self, "_manual_capture_start_generation", None)
                or not getattr(self, "_manual_hold_active", False)):
            return
        self._manual_capture_start_pending = False
        try:
            future.result()
        except Exception as exc:
            logger.exception("Audio capture failed to start")
            if getattr(self, "_manual_capture_owned", False):
                self._manual_capture_owned = False
                wav_bytes = self._capture.stop()
                self._spool_stopped_audio_capture(
                    wav_bytes, pathway="capture_start_failed", shift_held=False,
                    enter_held=False, elapsed_seconds=time.monotonic() - self._record_start_time,
                    discarded_for_short_shift_hold=False)
            self._manual_capture_start_failed = True
            self._manual_hold_active = False
            self._update_history_capture_controls()
            self._release_command_overlay_recording_load_shed()
            self._hide_recording_glow()
            if self._overlay is not None:
                self._overlay.flash_notice(
                    f"Microphone unavailable: {exc}",
                    hold=4.0,
                    fade=2.0,
                )
            if self._menubar is not None:
                self._menubar.set_recording(False)
                self._menubar.set_status_text(
                    "Microphone unavailable"
                )
            self._resume_handsfree_after_hold()
            return
        if self._menubar is not None:
            self._menubar.set_recording(True)
            self._menubar.set_status_text("Recording…")
        if self._overlay is not None:
            self._overlay.set_text("")
        if not getattr(self, "_handsfree_paused_for_hold", False):
            self._suspend_handsfree_for_hold_async()
        self._cap_fired = False
        self._last_preview_text = ""
        self._preview_cancelled_on_release = False
        self._preview_session_token = getattr(self, "_preview_session_token", 0) + 1
        self._is_speech = False
        self._force_preview_update = False
        if getattr(self, "_preview_done", None) is not None:
            self._preview_done.clear()

        # Start the adaptive preview loop
        self._preview_active = True
        token = self._preview_session_token
        self._preview_thread = threading.Thread(
            target=self._preview_loop, args=(token,), daemon=True
        )
        self._preview_thread.start()

    def _on_amplitude(self, rms: float) -> None:
        """Called from PortAudio thread — coalesce and marshal to main thread."""
        lock = getattr(self, "_amplitude_update_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._amplitude_update_lock = lock

        should_schedule = False
        with lock:
            self._latest_amplitude_rms = float(rms)
            if not getattr(self, "_amplitude_update_pending", False):
                self._amplitude_update_pending = True
                should_schedule = True

        if not should_schedule:
            return

        self.performSelectorOnMainThread_withObject_waitUntilDone_(
            "amplitudeUpdate:", None, False
        )

    def updateVadState_(self, is_speech_number) -> None:
        is_speech = bool(is_speech_number)

        # If transitioning from speech to silence, force one last preview update
        if getattr(self, "_is_speech", False) and not is_speech:
            self._force_preview_update = True

        self._is_speech = is_speech

        if self._menubar is not None:
            self._menubar.set_vad_state(is_speech, self._transcribing or self._capture.is_recording)

    def amplitudeUpdate_(self, rms_number) -> None:
        """Main thread: forward amplitude to glow and overlay text."""
        lock = getattr(self, "_amplitude_update_lock", None)
        if lock is not None:
            with lock:
                rms = getattr(self, "_latest_amplitude_rms", None)
                self._latest_amplitude_rms = None
                self._amplitude_update_pending = False
        else:
            rms = getattr(self, "_latest_amplitude_rms", None)
            self._latest_amplitude_rms = None
            self._amplitude_update_pending = False

        if rms is None:
            rms = float(rms_number)
        else:
            rms = float(rms)

        # Visibility guard: skip all overlay state updates when nothing is
        # shown. At 20-50 Hz this saves 5-6 CA/attribute ops per tick.
        glow_usable = self._glow is not None and not getattr(self, "_recording_glow_failed", False)
        glow_visible = glow_usable and getattr(self._glow, "_visible", False)
        overlay_visible = self._overlay is not None and getattr(self._overlay, "_visible", False)
        command_overlay = getattr(self, "_command_overlay", None)
        command_overlay_visible = (
            command_overlay is not None
            and getattr(command_overlay, "_visible", False)
        )
        if not glow_visible and not overlay_visible and not command_overlay_visible:
            return

        # VAD gating: if we are in silence, clamp the raw RMS to 0.0.
        # This prevents background noise (keyboard clacks, rustling) from
        # driving the visual glow and text breathing when speech isn't detected.
        # The glow system's own `_DECAY_FACTOR` will provide a smooth "ease out"
        # as it falls from its last speech value to zero.
        if not getattr(self, "_is_speech", True):
            rms = 0.0

        # Recording cap: check elapsed time on every amplitude tick
        if self._local_mode and _MAX_RECORD_SECS is not None and not self._cap_fired:
            elapsed = time.monotonic() - self._record_start_time
            _CAP_WARN_SECS = 3.0

            # Update countdown glow in the last 3 seconds
            warn_start = _MAX_RECORD_SECS - _CAP_WARN_SECS
            if elapsed >= warn_start and self._glow is not None:
                progress = min((elapsed - warn_start) / _CAP_WARN_SECS, 1.0)
                self._glow._cap_factor = 1.0 - progress  # linear

            # Fire the cap
            if elapsed >= _MAX_RECORD_SECS:
                self._cap_fired = True
                logger.warning(
                    "Recording capped at %.0fs (%.0fGB RAM) — transcribing what we have",
                    _MAX_RECORD_SECS, _RAM_GB,
                )
                self._detector.force_end()
                return

        if glow_usable:
            self._glow.update_amplitude(rms)
        if glow_usable:
            # Single brightness read — reuse for both overlay and command_overlay
            glow_brightness = getattr(self._glow, "_brightness", 0.0)
            if self._overlay is not None:
                if glow_brightness != getattr(self._overlay, "_brightness", 0.0):
                    self._overlay.set_brightness(glow_brightness)
                # Text breathing: glow's smoothed amplitude, scaled independently
                self._overlay.update_text_amplitude(
                    min(self._glow._smoothed_amplitude * 18.0, 1.0)
                )
                # Inner glow: track screen glow, saturate aggressively
                glow_opacity = self._glow._glow_layer.opacity()
                self._overlay.update_glow_amplitude(
                    min(glow_opacity * 2.5, 1.0),
                    cap_factor=self._glow._cap_factor,
                )
            self._sync_command_overlay_brightness()

    def _preview_loop(self, token: int | None = None) -> None:
        """Background thread: preview transcription during recording.

        Uses streaming (KV-cache reuse) when the client supports it,
        falling back to full-buffer re-transcription otherwise.
        """
        use_streaming = getattr(self._preview_client, 'supports_streaming', False)

        if use_streaming:
            self._preview_loop_streaming(token)
        else:
            self._preview_loop_batch(token)

    def _preview_loop_streaming(self, token: int | None = None) -> None:
        """Streaming preview: feed incremental audio chunks, read state.text."""
        inference_epoch = self._current_inference_epoch()
        _FEED_INTERVAL = 0.15  # feed new audio every 150ms
        token = getattr(self, "_preview_session_token", 0) if token is None else token
        delegated_to_batch = False

        try:
            # Wait for some audio to accumulate before first feed
            time.sleep(0.4)
            if token != getattr(self, "_preview_session_token", 0):
                return

            try:
                with self._local_inference_context(self._preview_client, inference_epoch=inference_epoch):
                    self._preview_client.start_stream()
            except InferenceCancelled:
                return
            except Exception:
                logger.exception("Failed to start streaming — falling back to batch")
                delegated_to_batch = True
                self._preview_loop_batch(token)
                return

            while self._preview_active:
                loop_start = time.monotonic()

                frames = self._capture.get_new_frames()

                is_speech = getattr(self, "_is_speech", True)
                force_update = getattr(self, "_force_preview_update", False)
                if not is_speech and not force_update:
                    elapsed = time.monotonic() - loop_start
                    remaining = _FEED_INTERVAL - elapsed
                    if remaining > 0 and self._preview_active:
                        time.sleep(remaining)
                    continue
                self._force_preview_update = False

                try:
                    with self._local_inference_context(self._preview_client, inference_epoch=inference_epoch):
                        text = self._preview_client.feed(frames)
                except InferenceCancelled:
                    return
                except Exception:
                    logger.debug("Streaming feed failed", exc_info=True)
                    time.sleep(0.5)
                    continue

                if text and self._preview_active:
                    self.performSelectorOnMainThread_withObject_waitUntilDone_(
                        "previewTextUpdate:", {"token": token, "text": text}, False
                    )

                elapsed = time.monotonic() - loop_start
                remaining = _FEED_INTERVAL - elapsed
                if remaining > 0 and self._preview_active:
                    time.sleep(remaining)
        finally:
            if not delegated_to_batch:
                # Clean up streaming state if preview client differs from final client,
                # so the upstream library doesn't hold stale KV cache / session state.
                if (
                    self._preview_client is not self._client
                    and getattr(self._preview_client, "has_active_stream", False)
                ):
                    try:
                        if getattr(self, "_preview_cancelled_on_release", False):
                            cancel_stream = getattr(self._preview_client, "cancel_stream", None)
                            if callable(cancel_stream):
                                cancel_stream()
                        else:
                            self._preview_client.finish_stream()
                    except Exception:
                        logger.debug("Preview stream cleanup failed", exc_info=True)
                if getattr(self, "_preview_done", None) is not None:
                    self._preview_done.set()

    def _preview_batch_intervals(self) -> tuple[float, float]:
        """Return (min_interval, initial_delay) for batch preview by backend."""
        backend = getattr(self, "_preview_backend", "local")
        if backend == "cloud":
            return (3.0, 1.0)
        if backend == "sidecar":
            return (0.75, 0.3)
        return (_LOCAL_PREVIEW_INTERVAL_S, 0.15)

    def _local_batch_preview_interval(self, default_interval: float) -> float:
        if getattr(self, "_preview_backend", "local") != "local":
            return default_interval
        command_overlay = getattr(self, "_command_overlay", None)
        if command_overlay is not None and bool(getattr(command_overlay, "_visible", False)):
            return _COMMAND_OVERLAY_LOCAL_PREVIEW_INTERVAL_S
        return default_interval

    def _preview_loop_batch(self, token: int | None = None) -> None:
        """Batch preview: re-transcribe the full buffer each tick.

        When the segment accumulator is active, only the tail audio (since the
        last segment boundary) is sent to the preview client; cached segment
        text is prepended to the result.
        """
        inference_epoch = self._current_inference_epoch()
        _MIN_INTERVAL, _INITIAL_DELAY = self._preview_batch_intervals()
        token = getattr(self, "_preview_session_token", 0) if token is None else token

        try:
            time.sleep(_INITIAL_DELAY)
            if token != getattr(self, "_preview_session_token", 0):
                return

            while self._preview_active:
                loop_start = time.monotonic()
                min_interval = self._local_batch_preview_interval(_MIN_INTERVAL)

                acc = getattr(self, "_segment_accumulator", None)
                use_segments = acc is not None and acc.count > 0

                if use_segments:
                    wav_bytes = self._capture.get_tail_buffer()
                    cached_prefix = acc.text
                else:
                    wav_bytes = self._capture.get_buffer()
                    cached_prefix = ""

                if not wav_bytes and not cached_prefix:
                    time.sleep(min(min_interval, 0.2))
                    continue

                is_speech = getattr(self, "_is_speech", True)
                force_update = getattr(self, "_force_preview_update", False)
                if not is_speech and not force_update:
                    elapsed = time.monotonic() - loop_start
                    remaining = min_interval - elapsed
                    if remaining > 0 and self._preview_active:
                        time.sleep(remaining)
                    continue
                self._force_preview_update = False

                try:
                    if wav_bytes:
                        with self._local_inference_context(self._preview_client, inference_epoch=inference_epoch):
                            tail_text = self._preview_client.transcribe(wav_bytes)
                    else:
                        tail_text = ""
                except InferenceCancelled:
                    return
                except Exception:
                    logger.debug("Preview transcription failed", exc_info=True)
                    time.sleep(0.5)
                    continue

                if use_segments:
                    parts = [p for p in (cached_prefix, tail_text) if p]
                    text = " ".join(parts)
                else:
                    text = tail_text

                if text and self._preview_active:
                    self.performSelectorOnMainThread_withObject_waitUntilDone_(
                        "previewTextUpdate:",
                        {"token": token, "text": text},
                        False,
                    )

                elapsed = time.monotonic() - loop_start
                remaining = min_interval - elapsed
                if remaining > 0 and self._preview_active:
                    time.sleep(remaining)
        finally:
            if getattr(self, "_preview_done", None) is not None:
                self._preview_done.set()

    def previewTextUpdate_(self, payload) -> None:
        """Main thread: update the overlay with preview transcription text."""
        if isinstance(payload, dict):
            token = payload.get("token")
            text = payload.get("text", "")
        else:
            token = None
            text = payload
        if token is not None and token != getattr(self, "_preview_session_token", token):
            logger.info(
                "Dropping stale preview update (token=%s current=%s len=%d)",
                token,
                getattr(self, "_preview_session_token", None),
                len(text),
            )
            return
        if not self._preview_active:
            logger.info(
                "Dropping preview update while preview inactive (token=%s current=%s len=%d)",
                token,
                getattr(self, "_preview_session_token", None),
                len(text),
            )
            return
        self._last_preview_text = text
        if self._overlay is not None:
            self._overlay.set_text(text)
            self._refresh_operator_ping_tokens_from_configured_event_log(
                update_status=False,
                summon_stack_body=False,
            )

    def _on_hold_end(
        self,
        shift_held: bool = False,
        enter_held: bool = False,
        approval_tap: bool = False,
        **_kwargs,  # absorb legacy toggle_command_overlay from any remaining callers
    ) -> None:
        if getattr(self, "_hold_rejected_during_warmup", False):
            self._hold_rejected_during_warmup = False
            logger.info(
                "Hold ended before models were ready — keeping startup status"
            )
            if not getattr(self, "_models_ready", True):
                self._refresh_startup_status()
            return

        # Legacy shim: older callers used space-rooted approval_tap.
        # New approval grammar is direct Enter/Delete callbacks instead.
        if approval_tap and getattr(self, "_pending_command_approval_active", False):
            logger.info("Approval tap — shift=%s", shift_held)
            if shift_held:
                self._cancel_pending_command_approval()
            else:
                self._approve_pending_command()
            return

        # ── Tray intercept ──
        # When the tray is active, gestures route through the tray handler.
        tray_active = getattr(self, "_tray_active", False)
        recovery_active = getattr(self, "_recovery_text", None) is not None
        if tray_active or recovery_active or getattr(self, "_recovery_hold_active", False):
            self._release_command_overlay_recording_load_shed()
            self._recovery_hold_active = False
            if shift_held:
                # Shift held + release spacebar from tray = navigate down (older)
                logger.info("Shift+space during tray — navigate down")
                self._tray_navigate_down()
            elif enter_held and tray_active:
                logger.info("Enter-first release during tray — sending current tray entry")
                self._tray_send_current()
            elif tray_active:
                # Spacebar from tray (tap or hold release) = insert
                logger.info("Spacebar during tray — inserting text")
                self._tray_insert_current()
            else:
                # Spacebar from recovery (non-tray) = retry insert
                logger.info("Spacebar during recovery — retrying Insert")
                self._recovery_retry_insert()
            return

        # ── Normal recording end ──
        logger.info("Hold ended — shift=%s enter=%s", shift_held, enter_held)
        capture_start_pending = getattr(self, "_manual_capture_start_pending", False)
        capture_start_failed = getattr(self, "_manual_capture_start_failed", False)
        self._manual_capture_start_failed = False
        self._manual_capture_start_generation = getattr(self, "_manual_capture_start_generation", 0) + 1
        self._manual_capture_start_pending = False
        self._manual_hold_active = False
        self._update_history_capture_controls()
        self._preview_active = False
        self._preview_cancelled_on_release = True
        self._release_command_overlay_recording_load_shed(
            delay=_RECORDING_LOAD_SHED_RELEASE_DELAY_S
        )
        # Capture the tail buffer BEFORE stop() clears segment state.
        # After stop(), get_tail_buffer() falls through to get_buffer() (the
        # entire recording) because _segment_cb is None — causing the final
        # text to contain cached-segments + full-audio ≈ doubled output.
        # Also snapshot the segment count so the worker can detect whether
        # stop() flushed an extra final segment (which overlaps the tail).
        acc = getattr(self, "_segment_accumulator", None)
        if acc is not None and acc.count > 0:
            self._pre_stop_tail_wav = self._capture.get_tail_buffer()
            self._pre_stop_segment_count = acc.count
        else:
            self._pre_stop_tail_wav = None
            self._pre_stop_segment_count = 0

        # Start visible release feedback before synchronous capture teardown
        # and WAV assembly. Even small stop/encode hiccups are felt as a
        # frozen release if the animation is queued afterward.
        if not shift_held and not enter_held:
            self._hide_recording_glow()
        if self._menubar is not None:
            self._menubar.set_vad_state(False, False)
            self._menubar.set_recording(False)
        wav_bytes = self._capture.stop() if getattr(self, "_manual_capture_owned", True) else b""
        self._manual_capture_owned = False
        elapsed = time.monotonic() - self._record_start_time if self._record_start_time else 0
        discarded_for_short_shift_hold = bool(shift_held and elapsed < 0.8)
        capture_id = self._spool_stopped_audio_capture(
            wav_bytes,
            pathway=(
                "command"
                if enter_held and self._command_client is not None
                else "tray"
                if shift_held
                else "text"
            ),
            shift_held=shift_held,
            enter_held=enter_held,
            elapsed_seconds=elapsed,
            discarded_for_short_shift_hold=discarded_for_short_shift_hold,
        )

        if wav_bytes and getattr(self, "_pending_command_approval_active", False):
            logger.info("New utterance captured while approval remains pending")

        # Short shift-hold (under 800ms of recording) = recall into tray
        if discarded_for_short_shift_hold:
            logger.info("Short shift-hold (%.0fms) — recalling into tray", elapsed * 1000)
            wav_bytes = b""  # force the empty-audio path

        if not wav_bytes:
            if capture_start_pending or capture_start_failed:
                logger.info("Hold ended without microphone startup; no recording or tray action")
                if self._overlay is not None:
                    self._overlay.hide()
                self._hide_recording_glow()
                if self._overlay is not None and capture_start_pending:
                    self._overlay.flash_notice(
                        "Microphone never started. No audio was recorded.", hold=4.0, fade=1.0)
                if self._menubar is not None:
                    self._menubar.set_status_text("Microphone did not start" if capture_start_pending
                                                  else "Microphone unavailable")
                self._resume_handsfree_after_hold()
                return
            logger.info(
                "No audio — instant path (shift=%s, enter=%s)",
                shift_held,
                enter_held,
            )
            if self._overlay is not None:
                self._overlay.hide()
            self._hide_recording_glow()
            if shift_held:
                recall_index = self._latest_tray_index_for_deck()
                if recall_index is not None:
                    logger.info(
                        "Shift+empty — recalling %s deck (stack has %d entries)",
                        self._active_tray_deck(),
                        len(self._tray_stack),
                    )
                    self._tray_active = True
                    self._detector.tray_active = True
                    self._tray_index = recall_index
                    self._show_tray_current(acknowledge=True)
                    return
                else:
                    logger.info(
                        "Shift+empty — no %s deck entries to recall",
                        self._active_tray_deck(),
                    )
            elif enter_held and self._command_client is not None:
                command_overlay_visible = (
                    self._command_overlay is not None
                    and getattr(self._command_overlay, "_visible", False)
                )
                try:
                    empty_enter_has_snapshot = self._last_command_overlay_snapshot() is not None
                except Exception:
                    empty_enter_has_snapshot = False
                record_command_overlay_trace(
                    "delegate.empty_enter_hold",
                    command_overlay_visible=command_overlay_visible,
                    detector_active=bool(
                        getattr(self._detector, "command_overlay_active", False)
                    ),
                    has_snapshot=empty_enter_has_snapshot,
                    transcribing=bool(getattr(self, "_transcribing", False)),
                )
                if not command_overlay_visible:
                    logger.info(
                        "Enter held on empty — recalling assistant overlay from slow toggle path"
                    )
                    self._toggle_command_overlay()
                    return
                logger.info("Enter held on empty — assistant path with no utterance")
            else:
                logger.info("Empty tap — no action")

            if not self._resume_handsfree_after_hold() and self._menubar is not None:
                self._menubar.set_status_text("Ready — hold spacebar")
            return

        if self._transcribing and not shift_held and not enter_held:
            self._parallel_insert_token += 1
            parallel_token = self._parallel_insert_token
            switcher_generation = getattr(
                self,
                "_manual_hold_switcher_generation",
                self._diaulos_switcher_presentation_generation(),
            )
            logger.info(
                "Plain hold during active turn — transcribing on parallel insert lane (token %d)",
                parallel_token,
            )
            if self._overlay is not None:
                self._overlay.hide()
            self._hide_recording_glow()
            thread = threading.Thread(
                target=self._parallel_insert_worker,
                args=(wav_bytes, parallel_token, switcher_generation),
                kwargs={
                    "capture_id": capture_id,
                    "switcher_intent": getattr(self, "_manual_hold_switcher_intent", False),
                },
                daemon=True,
            )
            thread.start()
            return

        # Invalidate any in-flight transcription so its result is discarded
        self._transcription_token += 1
        token = self._transcription_token

        self._transcribing = True
        self._transcribe_start = time.monotonic()

        if enter_held and self._command_client is not None:
            # Command pathway (enter held): transcribe then send to OMLX
            if self._menubar is not None:
                self._menubar.set_status_text("Transcribing command…")
            thread = threading.Thread(
                target=self._command_transcribe_worker,
                args=(wav_bytes, token),
                kwargs={"capture_id": capture_id},
                daemon=True,
            )
        elif shift_held:
            # Tray pathway: transcribe, then enter tray with the result.
            # Don't set _tray_active yet — defer until _enter_tray is called
            # from trayTranscriptionComplete_. Setting it prematurely would
            # let gestures fire on stale/empty stack state during transcription.
            if self._menubar is not None:
                self._menubar.set_status_text("Transcribing…")
            thread = threading.Thread(
                target=self._tray_transcribe_worker,
                args=(wav_bytes, token),
                kwargs={"capture_id": capture_id},
                daemon=True,
            )
        else:
            # Text pathway: transcribe and paste
            if os.environ.get("SPOKE_SUSPEND_PREVIEW_DURING_ASR", "0") == "1":
                optics_started = time.monotonic()
                try:
                    released = (
                        self._overlay.suspend_compositor_for_asr()
                        if self._overlay is not None else False
                    )
                    logger.info(
                        "Final ASR preview optics: suspended=true client_released=%s "
                        "capture_id=%s token=%s elapsed_ms=%.3f",
                        bool(released), capture_id, token,
                        (time.monotonic() - optics_started) * 1000.0,
                    )
                except Exception:
                    logger.warning(
                        "Final ASR preview optics: suspension failed capture_id=%s token=%s",
                        capture_id, token, exc_info=True,
                    )
            if self._menubar is not None:
                self._menubar.set_status_text("Transcribing…")
            switcher_generation = getattr(
                self,
                "_manual_hold_switcher_generation",
                self._diaulos_switcher_presentation_generation(),
            )
            thread = threading.Thread(
                target=self._transcribe_worker,
                args=(wav_bytes, token, switcher_generation),
                kwargs={
                    "capture_id": capture_id,
                    "switcher_intent": getattr(self, "_manual_hold_switcher_intent", False),
                },
                daemon=True,
            )
        thread.start()

    def _spool_stopped_audio_capture(
        self,
        wav_bytes: bytes,
        *,
        pathway: str,
        shift_held: bool,
        enter_held: bool,
        elapsed_seconds: float,
        discarded_for_short_shift_hold: bool,
        source: str = "manual_hold",
    ) -> str | None:
        if not wav_bytes:
            return
        spool = getattr(self, "_audio_spool", None)
        if spool is None:
            return
        try:
            record = spool.spool_capture(
                wav_bytes,
                metadata={
                    "preserve_audio": True,
                    "source": source,
                    "pathway": pathway,
                    "shift_held": shift_held,
                    "enter_held": enter_held,
                    "elapsed_seconds": elapsed_seconds,
                    "discarded_for_short_shift_hold": discarded_for_short_shift_hold,
                    "preview_backend": getattr(self, "_preview_backend", None),
                    "preview_model": getattr(self, "_preview_model_id", None),
                    "transcription_backend": getattr(self, "_whisper_backend", None),
                    "transcription_model": getattr(self, "_transcription_model_id", None),
                },
            )
        except Exception:
            logger.exception("Failed to spool stopped audio capture")
            return
        if record is not None:
            logger.info(
                "Audio capture spooled: %s (%d bytes)",
                record.wav_path,
                record.byte_count,
            )
            return record.capture_id if isinstance(record.capture_id, str) else None

    def _set_history_model(self, backend: str, model: str) -> None:
        route = {"backend": backend, "model": model}
        self._save_preference("retranscription_route", route)
        self._history_model = route

    def _history_live_busy(self) -> bool:
        return bool(getattr(self, "_manual_hold_active", False)
                    or getattr(self, "_manual_capture_start_pending", False)
                    or getattr(getattr(self, "_handsfree", None), "is_dictating", False) is True
                    or self._capture.is_recording or self._transcribing
                    or self._dictation_delivery_records()
                    or getattr(self, "_dictation_paste_in_flight", False))

    def _update_history_capture_controls(self) -> None:
        history = getattr(self, "_recording_history", None)
        if history is not None and getattr(history, "_window", None) is not None:
            history._update_controls()

    def _history_can_take_over(self) -> bool:
        control = getattr(self, "_inference_control", None)
        accumulator = getattr(self, "_segment_accumulator", None)
        segmented_work = getattr(self, "_vad_active_for_hold", False) and (
            self._transcribing
            or (accumulator is not None and not accumulator.wait(timeout=0.0)))
        return bool(control is not None and control.can_cancel
                    and not getattr(self, "_manual_hold_active", False)
                    and not getattr(self, "_manual_capture_start_pending", False)
                    and getattr(getattr(self, "_handsfree", None), "is_dictating", False) is not True
                    and (not self._transcribing
                         or getattr(self._client, "supports_cancellation", False) is True)
                    and not self._capture.is_recording
                    and not segmented_work
                    and not self._dictation_delivery_records()
                    and not getattr(self, "_dictation_paste_in_flight", False))

    def _cancel_transcription_for_recovery(self) -> bool:
        def invalidate():
            self._transcription_token += 1
            self._parallel_insert_token += 1
            self._preview_session_token += 1
        if (not self._history_can_take_over()
                or not self._inference_control.cancel(invalidate=invalidate)):
            return False
        self._preview_active = False
        self._transcribing = False
        if self._overlay is not None:
            self._overlay.hide()
        if self._glow is not None:
            self._glow.hide()
        logger.info("User stopped transcription work for History recovery; old delivery tokens invalidated")
        return True

    def _show_recording_history(self) -> None:
        from .recording_history_window import RecordingHistoryWindow
        if getattr(self, "_recording_history", None) is None:
            self._recording_history = RecordingHistoryWindow.alloc().initWithDelegate_(self)
        previous, focus = self._replace_popup(self._recording_history)
        self._recording_history._on_close = self._dismiss_monitor_windows
        self._recording_history.show(previous_app=previous, previous_focus=focus)

    def _popup_hosts(self):
        hosts = list(getattr(self, "_monitor_windows", {}).values())
        history = getattr(self, "_recording_history", None)
        if history is not None:
            hosts.append(history)
        switcher = getattr(self, "_diaulos_switcher", None)
        if switcher is not None:
            hosts.append(switcher)
        return hosts

    def _popup_window(self, host):
        return (host._panel if host is getattr(self, "_diaulos_switcher", None)
                else getattr(host, "_window", None))

    def _popup_visible(self, host):
        if host is getattr(self, "_diaulos_switcher", None):
            return host.visible
        window = self._popup_window(host)
        return (window is not None and window.isVisible()
                and getattr(host, "_popup_visible", True) is not False)

    def _popup_owns_key(self, host):
        from .window_focus import window_owns_key
        return window_owns_key(self._popup_window(host))

    def _close_popup(self, host, restore_focus=False):
        if host is getattr(self, "_diaulos_switcher", None):
            host.hide(restore_previous=restore_focus, force=not restore_focus)
        elif restore_focus:
            host.dismiss()
        else:
            host.dismiss(restore_focus=False)

    def _replace_popup(self, target):
        previous = focus = None
        self._active_popup = target
        self._monitor_dismissing = True
        try:
            for host in self._popup_hosts():
                if host is target:
                    continue
                window = self._popup_window(host)
                if self._popup_visible(host):
                    if self._popup_owns_key(host):
                        previous, focus = host._previous_app, host._focus_return
                    self._close_popup(host)
                elif getattr(host, "_shell_host", None) is not None:
                    # A dismissed window's optical tail must not survive replacement.
                    host._finish_shell()
        finally:
            self._monitor_dismissing = False
        target._delegate = self
        return previous, focus

    def _toggle_fleet_monitor(self) -> None:
        self._toggle_monitor("fleet")

    def _toggle_greenroom_monitor(self) -> None:
        self._toggle_monitor("greenroom")

    def _toggle_monitor(self, name) -> None:
        windows = self._monitor_windows
        host = windows.get(name)
        if host is not None and self._popup_visible(host):
            self._dismiss_monitor_windows()
            return
        if host is None:
            from .monitor_window import MonitorWindow
            host = MonitorWindow.alloc().initWithMonitor_(name)
            windows[name] = host
        host._on_close = self._dismiss_monitor_windows
        previous, previous_focus = self._replace_popup(host)
        host.show(previous_app=previous, previous_focus=previous_focus)

    def _dismiss_monitor_windows(self, closing=None) -> None:
        if closing is not None and closing is not getattr(self, "_active_popup", None):
            return
        if getattr(self, "_monitor_dismissing", False):
            return
        self._active_popup = None
        self._monitor_dismissing = True
        try:
            hosts = [host for host in self._popup_hosts() if host is not closing]
            hosts.sort(key=self._popup_owns_key)
            for host in hosts:
                if self._popup_visible(host):
                    self._close_popup(host, restore_focus=(closing is None
                                      and self._popup_owns_key(host)))
                elif getattr(host, "_shell_host", None) is not None:
                    host._finish_shell()
        finally:
            self._monitor_dismissing = False

    def _monitor_space(self) -> None:
        for host in self._monitor_windows.values():
            if host._window is not None and host._window.isKeyWindow():
                host.space()
                return

    def _monitor_navigate(self, direction) -> None:
        for host in self._monitor_windows.values():
            if host._window is not None and host._window.isKeyWindow():
                host.navigate(direction)
                return

    def _monitor_window_is_key(self) -> bool:
        return any(host._window is not None and host._window.isKeyWindow()
                   for host in getattr(self, "_monitor_windows", {}).values())

    def _monitor_key_context(self):
        return next((name for name, host in getattr(self, "_monitor_windows", {}).items()
                     if host._window is not None and host._window.isKeyWindow()), None)

    def _toggle_recording_history(self) -> None:
        history = getattr(self, "_recording_history", None)
        window = getattr(history, "_window", None)
        if window is not None and self._popup_visible(history):
            self._dismiss_monitor_windows()
        else:
            self._show_recording_history()

    def _recording_history_is_key(self) -> bool:
        history = getattr(self, "_recording_history", None)
        window = getattr(history, "_window", None)
        return bool(window is not None and window.isKeyWindow())

    def _history_model_available(self, model: str) -> bool:
        if model in {COHERE2_MODEL, _NEMOTRON_CPU_MODEL_ID, _WHISPER_CPP_COREML_MODEL_ID}:
            return self._model_allowed(model)
        from .transcribe_local import _resolve_cached_model_source, _huggingface_hub_cache_dir
        if model.startswith("mlx-community/"):
            return Path(_resolve_cached_model_source(model)).is_dir()
        snapshots = _huggingface_hub_cache_dir() / f"models--{model.replace('/', '--')}" / "snapshots"
        return snapshots.is_dir() and any((p / "config.json").is_file() for p in snapshots.iterdir())

    def _history_model_options(self) -> list[dict]:
        choices = [
            {"route": {"backend": "local", "model": model},
             "label": label, "available": self._history_model_available(model)}
            for model, label in self._MODEL_OPTIONS if model not in self._PREVIEW_ONLY_MODELS
        ]
        for backend, label in (("sidecar", "Sidecar"), ("cloud", "Cloud")):
            url, key = self._resolve_whisper_endpoint(backend)
            if url and (backend != "cloud" or key):
                model = self._whisper_cloud_model if backend == "cloud" else self._transcription_model_id
                if model == COHERE2_MODEL:
                    model = self._default_transcription_model()
                choices.append({"route": {"backend": backend, "model": model},
                                "label": f"{label}: {model}", "available": True})
        return choices

    def _build_history_client(self, route: dict):
        backend, model = route["backend"], route["model"]
        if backend == "local":
            if not self._history_model_available(model):
                raise ValueError(f"Requested recovery model is not installed: {model}")
            return self._build_client("", model)
        if backend not in {"sidecar", "cloud"}:
            raise ValueError(f"Unknown recovery backend: {backend}")
        url, key = self._resolve_whisper_endpoint(backend)
        if not url or (backend == "cloud" and not key):
            raise ValueError(f"Recovery backend is not configured: {backend}")
        return self._build_client(url, model, api_key=key)

    def _transcribe_with_history(self, wav_bytes, *, capture_id=None, release_cutover=False,
                                history_ref=None, inference_epoch=None):
        from .recording_history import client_receipt

        trace = getattr(self, "_history_trace", None)
        if trace is None:
            trace = self._history_trace = threading.local()
        trace.routes = []
        trace.inference_timings = []
        control = getattr(self, "_inference_control", None)
        trace.inference_epoch = (control.epoch if inference_epoch is None and control is not None
                                 else inference_epoch)
        started = time.monotonic()
        spool, attempt_id = None, None
        text, error, cancelled = None, None, False
        try:
            if capture_id:
                spool = self._audio_spool
                requested = {"backend": self._whisper_backend, "model": self._transcription_model_id}
                try:
                    attempt_id = spool.start_attempt(capture_id, requested=requested)
                    if history_ref is not None:
                        history_ref.update(capture_id=capture_id, attempt_id=attempt_id)
                except Exception:
                    logger.exception("Could not start recording history attempt for %s", capture_id)
            text = self._transcribe_final_buffer(wav_bytes, release_cutover=release_cutover)
            return text
        except InferenceCancelled as exc:
            cancelled, error = True, str(exc)
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if attempt_id:
                try:
                    routes = trace.routes
                    spool.finish_attempt(
                        capture_id, attempt_id, text=text, error=error,
                        effective=routes[-1] if routes else {} if cancelled else client_receipt(self._client),
                        wall_seconds=time.monotonic() - started,
                        evidence={"routes": routes, "delivery": "not_verified",
                                  "local_inference": trace.inference_timings},
                        cancelled=cancelled,
                    )
                except Exception:
                    logger.exception("Could not finish recording history attempt %s", attempt_id)
            trace.routes = None
            trace.inference_timings = None
            trace.inference_epoch = None

    def _record_history_delivery(self, history, state, detail="") -> None:
        if not history:
            return
        try:
            spool = self._audio_spool
            capture_id, attempt_id = history["capture_id"], history["attempt_id"]

            def write_receipt():
                try:
                    spool.record_delivery(capture_id, attempt_id, state=state, detail=detail)
                except Exception:
                    logger.exception("Could not record dictation delivery %s", state)

            # Terminal transcripts are already durable. Receipt I/O must not
            # hold up paste or clipboard release; one worker preserves order.
            with _DELIVERY_RECEIPT_LOCK:
                if getattr(self, "_delivery_receipts_closed", False):
                    raise RuntimeError("Delivery receipt writer is closed")
                executor = getattr(self, "_delivery_receipt_executor", None)
                if executor is None:
                    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spoke-delivery")
                    self._delivery_receipt_executor = executor
                executor.submit(write_receipt)
        except Exception:
            logger.exception("Could not queue dictation delivery receipt %s", state)

    def _drain_delivery_receipts(self) -> None:
        with _DELIVERY_RECEIPT_LOCK:
            self._delivery_receipts_closed = True
            executor = getattr(self, "_delivery_receipt_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)

    def _history_route_receipt(self, client, error=None) -> None:
        trace = getattr(getattr(self, "_history_trace", None), "routes", None)
        if trace is not None:
            from .recording_history import client_receipt
            receipt = client_receipt(client)
            if error is not None:
                receipt["error"] = str(error)
            trace.append(receipt)

    def _on_approval_enter_pressed(self, *, shift_held: bool = False) -> None:
        """Approve the pending command from the dedicated approval grammar."""
        if not getattr(self, "_pending_command_approval_active", False):
            return
        logger.info("Approval enter — shift=%s", shift_held)
        self._approve_pending_command()

    def _on_approval_delete_pressed(self) -> None:
        """Reject the pending command from the dedicated approval grammar."""
        if not getattr(self, "_pending_command_approval_active", False):
            return
        logger.info("Approval delete — cancelling pending command")
        self._cancel_pending_command_approval()

    def _transcribe_segments_and_tail(self, wav_bytes: bytes) -> str | None:
        """Try segment-accelerated transcription.  Returns final text, or None
        to signal the caller should fall back to full-buffer transcription."""
        acc = getattr(self, "_segment_accumulator", None)
        if acc is None or acc.count == 0:
            return None

        # Use the tail buffer captured before stop() cleared segment state.
        # After stop(), capture.get_tail_buffer() falls through to get_buffer()
        # (the entire recording) because _segment_cb is already None — which
        # would produce cached-segments + full-audio ≈ doubled output.
        pre_stop_tail = getattr(self, "_pre_stop_tail_wav", None)
        self._pre_stop_tail_wav = None

        # Check whether stop() flushed the final in-progress speech as an
        # extra segment.  If the accumulator count grew beyond what was
        # dispatched during recording, the tail audio is already covered.
        pre_stop_count = getattr(self, "_pre_stop_segment_count", 0)
        self._pre_stop_segment_count = 0

        # Wait for any in-flight segment transcriptions to land.
        # Cloud endpoints can take >10s on congested connections.
        if not acc.wait(timeout=30.0):
            logger.warning(
                "Segment accumulator timed out with %d pending — falling back to full buffer",
                acc._pending,
            )
            return None
        cached = acc.text

        # If stop() flushed the final segment (count grew after we captured
        # the tail), that audio is already in the accumulator — skip tail.
        final_flushed = acc.count > pre_stop_count

        # Transcribe the tail — audio recorded after the last segment boundary.
        tail_wav = pre_stop_tail if pre_stop_tail is not None else b""
        tail_text = ""
        if tail_wav and not final_flushed:
            try:
                tail_text = self._client.transcribe(tail_wav)
            except Exception:
                logger.exception("Tail transcription failed — falling back to full buffer")
                return None

        parts = [p for p in (cached, tail_text) if p]
        text = " ".join(parts)
        logger.info(
            "Segment-accelerated transcription: %d segments cached, tail=%d bytes, "
            "final_flushed=%s, result=%r",
            acc.count, len(tail_wav) if tail_wav else 0, final_flushed, text[:80],
        )
        return text

    def _transcribe_full_buffer(self, wav_bytes: bytes, client=None) -> str:
        """Run full-buffer transcription with bounded local-Whisper recovery."""
        active_client = self._client if client is None else client
        if isinstance(active_client, LocalTranscriptionClient):
            return self._transcribe_local_whisper_with_recovery(wav_bytes, active_client)
        with self._local_inference_context(active_client):
            try:
                return active_client.transcribe(wav_bytes)
            finally:
                self._history_route_receipt(active_client)

    def _transcribe_contention_buffer(self, wav_bytes: bytes) -> str:
        """Transcribe the stopped buffer once, bypassing latency shortcuts.

        Earlier contention experiments split audio into short WAV chunks,
        transcribed each chunk independently, and text-stitched the outputs.
        Whisper already windows internally; multiplying decoder calls loses
        context, adds heavy overhead, and creates seam damage.  Keep contention
        mode as a custody route, not a fan-out ASR route.
        """
        logger.info(
            "Audio contention mode: transcribing full stopped buffer (%d bytes)",
            len(wav_bytes),
        )
        return self._transcribe_full_buffer(wav_bytes)

    def _wait_for_preview_finalization(self, *, release_cutover: bool = False) -> None:
        """Wait for preview wind-down unless the final route must avoid latency traps."""
        if _audio_contention_mode_enabled():
            logger.info(
                "Audio contention mode: skipping preview wind-down before final transcription"
            )
            return
        if self._preview_thread is None or release_cutover:
            return
        if getattr(self, "_preview_done", None) is not None:
            self._preview_done.wait(timeout=2.0)
        self._preview_thread.join(timeout=2.0)
        self._preview_thread = None

    def _cancel_preview_stream_for_full_buffer(self) -> None:
        if (
            getattr(self._client, "supports_streaming", False)
            and self._client is self._preview_client
            and getattr(self._client, "has_active_stream", False)
        ):
            cancel_stream = getattr(self._client, "cancel_stream", None)
            if callable(cancel_stream):
                cancel_stream()

    def _transcribe_final_buffer(self, wav_bytes: bytes, *, release_cutover: bool = False) -> str:
        """Choose the final transcription route for all hold-release pathways."""
        raw_full_buffer_required = not getattr(
            self, "_vad_active_for_hold", vad_enabled()
        )
        if _audio_contention_mode_enabled():
            self._cancel_preview_stream_for_full_buffer()
            return self._transcribe_contention_buffer(wav_bytes)
        if raw_full_buffer_required:
            self._cancel_preview_stream_for_full_buffer()
            logger.info(
                "VAD disabled: final transcription uses the stopped raw "
                "full buffer as sole audio authority (%d bytes)",
                len(wav_bytes),
            )
            return self._transcribe_full_buffer(wav_bytes)

        text = self._transcribe_segments_and_tail(wav_bytes)
        if text is not None:
            return text

        if (
            release_cutover
            and getattr(self._client, "supports_streaming", False)
            and self._client is self._preview_client
            and getattr(self._client, "has_active_stream", False)
        ):
            self._cancel_preview_stream_for_full_buffer()
            return self._transcribe_full_buffer(wav_bytes)
        if (
            getattr(self._client, "supports_streaming", False)
            and self._client is self._preview_client
            and getattr(self._client, "has_active_stream", False)
        ):
            with self._local_inference_context(self._client):
                return self._client.finish_stream()
        return self._transcribe_full_buffer(wav_bytes)

    def _transcribe_local_whisper_with_recovery(
        self, wav_bytes: bytes, client: LocalTranscriptionClient
    ) -> str:
        """Try MLX once, then cross to the independent WhisperKit route."""
        try:
            with self._local_inference_context(client):
                try:
                    text = client.transcribe(wav_bytes)
                finally:
                    self._history_route_receipt(client)
            if not text.strip():
                raise RuntimeError("Local Whisper returned a blank final transcript")
            return text
        except InferenceCancelled:
            raise
        except Exception as local_error:
            logger.warning(
                "Local Whisper finalization failed; crossing to independent ASR recovery",
                exc_info=True,
            )
            unload = getattr(client, "unload", None)
            if callable(unload):
                unload()

            recovery_client = getattr(self, "_asr_recovery_client", None)
            if recovery_client is None:
                recovery_client = WhisperKitRecoveryClient()
                self._asr_recovery_client = recovery_client
            try:
                with self._local_inference_context(recovery_client):
                    try:
                        return recovery_client.transcribe(wav_bytes)
                    finally:
                        self._history_route_receipt(recovery_client)
            except InferenceCancelled:
                raise
            except Exception as recovery_error:
                logger.exception("Independent ASR recovery failed")
                raise RuntimeError(
                    "Local transcription and independent WhisperKit recovery failed: "
                    f"local={local_error}; recovery={recovery_error}"
                ) from recovery_error

    def _transcribe_worker(
        self,
        wav_bytes: bytes,
        token: int,
        switcher_generation: int | None = None,
        *, capture_id: str | None = None, switcher_intent: bool = False,
    ) -> None:
        """Background thread: finalize transcription and marshal result to main thread."""
        inference_epoch = self._current_inference_epoch()
        release_cutover = getattr(self, "_preview_cancelled_on_release", False)

        # Normally we wait for preview shutdown before the final pass. On release
        # cutover or contention mode, stop blocking on preview wind-down and let
        # the final route own recovery from the stopped capture.
        self._wait_for_preview_finalization(release_cutover=release_cutover)

        if (getattr(self, "_inference_control", None) is not None
                and token != self._transcription_token):
            return
        history = {}
        try:
            text = self._transcribe_with_history(wav_bytes, capture_id=capture_id, release_cutover=release_cutover,
                                                 history_ref=history, inference_epoch=inference_epoch)
        except Exception as exc:
            logger.exception("Transcription failed")
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "transcriptionFailed:",
                {"token": token, "error": str(exc),
                 "switcher_generation": switcher_generation,
                 "switcher_intent": switcher_intent},
                False,
            )
            return

        elapsed_ms = (time.monotonic() - self._transcribe_start) * 1000
        self.performSelectorOnMainThread_withObject_waitUntilDone_(
            "transcriptionComplete:",
            {
                "token": token,
                "text": text,
                "elapsed_ms": elapsed_ms,
                "switcher_generation": switcher_generation,
                "switcher_intent": switcher_intent,
                **({"history": history} if history else {}),
            },
            False,
        )

    def _parallel_insert_worker(
        self,
        wav_bytes: bytes,
        token: int,
        switcher_generation: int | None = None,
        *, capture_id: str | None = None, switcher_intent: bool = False,
    ) -> None:
        """Background thread: transcribe a plain-space recording without disturbing
        an active assistant turn."""
        inference_epoch = self._current_inference_epoch()
        release_cutover = getattr(self, "_preview_cancelled_on_release", False)

        self._wait_for_preview_finalization(release_cutover=release_cutover)

        if (getattr(self, "_inference_control", None) is not None
                and token != self._parallel_insert_token):
            return
        history = {}
        try:
            text = self._transcribe_with_history(wav_bytes, capture_id=capture_id, release_cutover=release_cutover,
                                                 history_ref=history, inference_epoch=inference_epoch)
        except Exception as exc:
            logger.exception("Parallel insert transcription failed")
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "parallelTranscriptionFailed:",
                {"token": token, "error": str(exc)},
                False,
            )
            return

        elapsed_ms = (time.monotonic() - self._transcribe_start) * 1000
        self.performSelectorOnMainThread_withObject_waitUntilDone_(
            "parallelTranscriptionComplete:",
            {
                "token": token,
                "text": text,
                "elapsed_ms": elapsed_ms,
                "switcher_generation": switcher_generation,
                "switcher_intent": switcher_intent,
                **({"history": history} if history else {}),
            },
            False,
        )

    _INSERT_GRACE_S = 0.35  # grace window before auto-insert after transcription
    _INSERT_OVERLAY_FADE_OUT_S = 0.12

    def _diaulos_switcher_presentation_generation(self) -> int:
        switcher = getattr(self, "_diaulos_switcher", None)
        generation = getattr(switcher, "presentation_generation", 0)
        return generation if isinstance(generation, int) else 0

    def _route_text_to_visible_diaulos_switcher(
        self,
        text: str,
        *,
        switcher_generation: int | None = None,
        resume_handsfree: bool = True,
    ) -> bool:
        switcher = getattr(self, "_diaulos_switcher", None)
        if (
            switcher is None
            or not getattr(switcher, "visible", False)
            or not switcher.accepts_dictation()
            or (
                switcher_generation is not None
                and switcher_generation
                != self._diaulos_switcher_presentation_generation()
            )
        ):
            return False

        self._add_tray_entry(text, owner="user", activate=False)
        match_count = switcher.set_dictation_filter(text)
        if match_count is None:
            logger.info(
                "Diaulos focus already committed; preserved dictation without retargeting"
            )
            status = "Diaulos focus committed — dictation saved to tray"
        elif match_count == 0:
            logger.warning(
                "Diaulos filter matched no live candidates; "
                "preserved final dictation in tray"
            )
            status = "No live Diaulos matches — dictation saved to tray"
        else:
            logger.info("Preserved Diaulos filter dictation in tray")
            status = "Diaulos filter updated"

        if self._menubar is not None:
            self._menubar.set_status_text(status)
        if self._overlay is not None:
            self._overlay.hide()
        if resume_handsfree:
            self._resume_handsfree_after_hold()
        return True

    def _preserve_changed_switcher_dictation(
        self, text: str, history: dict | None, *, resume_handsfree: bool
    ) -> None:
        self._add_tray_entry(text, owner="user", activate=False)
        self._record_history_delivery(history, "saved_to_tray_focus_changed")
        logger.warning("Teleporter focus changed; preserved dictation in tray")
        if self._menubar is not None:
            self._menubar.set_status_text("Focus changed — dictation saved to tray")
        if self._overlay is not None:
            self._overlay.hide()
        if resume_handsfree:
            self._resume_handsfree_after_hold()

    def _dictation_delivery_records(self) -> dict[str, PendingDictationDelivery]:
        records = getattr(self, "_pending_dictation_deliveries", None)
        if not isinstance(records, dict):
            records = {}
            self._pending_dictation_deliveries = records
        return records

    def _refresh_grace_cancel_callback(self) -> None:
        cancellable_states = {"grace", "ready"}
        has_cancellable = any(
            delivery.state in cancellable_states
            for delivery in self._dictation_delivery_records().values()
        )
        self._detector._on_enter_cancel_grace = (
            self._cancel_grace_insert if ENTER_COMMANDS_ENABLED and has_cancellable else None
        )

    def _delivery_for_timer(
        self,
        timer,
        *,
        expected_state: str,
    ) -> PendingDictationDelivery | None:
        delivery_id = None
        if timer is not None:
            try:
                candidate = timer.userInfo()
            except Exception:
                candidate = None
            if isinstance(candidate, str):
                delivery_id = candidate

        records = self._dictation_delivery_records()
        if delivery_id is not None:
            delivery = records.get(delivery_id)
            if delivery is not None and delivery.state == expected_state:
                return delivery
            return None

        return next(
            (
                delivery
                for delivery in records.values()
                if delivery.state == expected_state
            ),
            None,
        )

    def _schedule_dictation_delivery(
        self,
        *,
        text: str,
        switcher_generation: int | None,
        lane: str,
        token: int,
        history: dict | None = None,
        switcher_intent: bool = False,
    ) -> None:
        delivery_id = f"{lane}:{token}"
        records = self._dictation_delivery_records()
        if delivery_id in records:
            logger.warning("Ignoring duplicate dictation delivery %s", delivery_id)
            return
        if switcher_generation is None:
            switcher_generation = self._diaulos_switcher_presentation_generation()

        delivery = PendingDictationDelivery(
            delivery_id=delivery_id,
            text=text,
            switcher_generation=switcher_generation,
            lane=lane,
            token=token,
            history=history,
            switcher_intent=switcher_intent,
        )
        records[delivery_id] = delivery
        self._refresh_grace_cancel_callback()
        if not ENTER_COMMANDS_ENABLED:
            delivery.state = "ready"
            self._drain_dictation_deliveries()
            return
        if self._overlay is not None:
            self._overlay.start_insert_windup()
        from Foundation import NSTimer
        delivery.grace_timer = (
            NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                self._INSERT_GRACE_S,
                self,
                "graceTimerFired:",
                delivery_id,
                False,
            )
        )

    def _remove_dictation_delivery(self, delivery_id: str) -> None:
        self._dictation_delivery_records().pop(delivery_id, None)
        self._refresh_grace_cancel_callback()

    def _drain_dictation_deliveries(self) -> None:
        if getattr(self, "_dictation_paste_in_flight", False):
            return

        records = self._dictation_delivery_records()
        while records:
            delivery = next(iter(records.values()))
            if delivery.state != "ready":
                self._refresh_grace_cancel_callback()
                return

            if delivery.switcher_intent:
                if self._route_text_to_visible_diaulos_switcher(
                    delivery.text,
                    switcher_generation=delivery.switcher_generation,
                    resume_handsfree=False,
                ):
                    self._record_history_delivery(delivery.history, "routed_to_switcher")
                else:
                    self._preserve_changed_switcher_dictation(
                        delivery.text, delivery.history, resume_handsfree=False
                    )
                self._remove_dictation_delivery(delivery.delivery_id)
                records = self._dictation_delivery_records()
                continue

            self._inject_result_text(
                delivery.text,
                delivery.status_text,
                switcher_generation=delivery.switcher_generation,
                delivery_id=delivery.delivery_id,
            )
            return

        self._refresh_grace_cancel_callback()
        self._resume_handsfree_after_hold()

    def transcriptionComplete_(self, payload: dict) -> None:
        """Main thread: inject transcribed text at cursor (with grace window)."""
        if payload["token"] != self._transcription_token:
            logger.info("Discarding stale transcription (token %d)", payload["token"])
            self._record_history_delivery(payload.get("history"), "delivery_skipped_stale")
            return
        self._transcribing = False
        text = payload["text"]
        switcher_intent = bool(payload.get("switcher_intent", False))
        switcher_generation = payload.get("switcher_generation")
        has_pending_delivery = bool(self._dictation_delivery_records())
        if text and switcher_intent and not has_pending_delivery:
            if self._route_text_to_visible_diaulos_switcher(
                text, switcher_generation=switcher_generation
            ):
                self._record_history_delivery(payload.get("history"), "routed_to_switcher")
            else:
                self._preserve_changed_switcher_dictation(
                    text, payload.get("history"), resume_handsfree=True
                )
            return
        diaulos_switcher = getattr(self, "_diaulos_switcher", None)
        if (
            not text
            and switcher_intent
            and diaulos_switcher is not None
            and getattr(diaulos_switcher, "visible", False)
            and diaulos_switcher.accepts_dictation()
            and switcher_generation == self._diaulos_switcher_presentation_generation()
        ):
            diaulos_switcher.show_error("No speech recognized")
            if self._overlay is not None:
                self._overlay.hide()
            self._resume_handsfree_after_hold()
            return
        if text:
            elapsed_ms = payload.get("elapsed_ms", 0)
            logger.info("Transcribed: %r (%.0fms) — scheduling delivery", text, elapsed_ms)
            self._schedule_dictation_delivery(
                text=text,
                switcher_generation=payload.get("switcher_generation"),
                lane="primary",
                token=payload["token"],
                history=payload.get("history"),
                switcher_intent=switcher_intent,
            )
            return
        if self._overlay is not None:
            self._overlay.hide()
        if not self._resume_handsfree_after_hold() and self._menubar is not None:
            self._menubar.set_status_text("Ready — hold spacebar")

    def parallelTranscriptionComplete_(self, payload: dict) -> None:
        """Main thread: inject a parallel plain-space transcription at cursor."""
        if payload["token"] != self._parallel_insert_token:
            logger.info("Discarding stale parallel transcription (token %d)", payload["token"])
            self._record_history_delivery(payload.get("history"), "delivery_skipped_stale")
            return
        text = payload["text"]
        switcher_intent = bool(payload.get("switcher_intent", False))
        if text and switcher_intent and not self._dictation_delivery_records():
            if self._route_text_to_visible_diaulos_switcher(
                text, switcher_generation=payload.get("switcher_generation")
            ):
                self._record_history_delivery(payload.get("history"), "routed_to_switcher")
            else:
                self._preserve_changed_switcher_dictation(
                    text, payload.get("history"), resume_handsfree=True
                )
            return
        if text:
            elapsed_ms = payload.get("elapsed_ms", 0)
            logger.info(
                "Parallel transcription: %r (%.0fms) — scheduling delivery",
                text,
                elapsed_ms,
            )
            self._schedule_dictation_delivery(
                text=text,
                switcher_generation=payload.get("switcher_generation"),
                lane="parallel",
                token=payload["token"],
                history=payload.get("history"),
                switcher_intent=switcher_intent,
            )

    def graceTimerFired_(self, timer) -> None:
        """Grace window expired — proceed with insert."""
        delivery = self._delivery_for_timer(timer, expected_state="grace")
        if delivery is None:
            return
        delivery.grace_timer = None
        delivery.state = "ready"
        logger.info(
            "Grace window expired for %s — delivery eligible: %r",
            delivery.delivery_id,
            delivery.text,
        )
        self._refresh_grace_cancel_callback()
        self._drain_dictation_deliveries()

    def _cancel_grace_insert(self) -> None:
        """Preserve every not-yet-pasted delivery, then toggle the overlay once."""
        records = self._dictation_delivery_records()
        cancelled = [
            delivery
            for delivery in records.values()
            if delivery.state in {"grace", "ready"}
        ]
        for delivery in cancelled:
            if delivery.grace_timer is not None:
                delivery.grace_timer.invalidate()
            self._add_tray_entry(delivery.text, owner="user", activate=False)
            self._record_history_delivery(delivery.history, "saved_to_tray_grace_cancelled")
            records.pop(delivery.delivery_id, None)
        self._refresh_grace_cancel_callback()
        if cancelled:
            logger.info(
                "Grace insert cancelled — preserved %d deliveries before overlay toggle",
                len(cancelled),
            )
        if self._overlay is not None:
            self._overlay.cancel_insert_windup()
        if cancelled:
            self._toggle_command_overlay()
            if not getattr(self, "_dictation_paste_in_flight", False):
                self._resume_handsfree_after_hold()

    def transcriptionFailed_(self, payload: dict) -> None:
        """Main thread: handle transcription error."""
        if payload["token"] != self._transcription_token:
            return  # stale failure, ignore
        self._transcribing = False
        diaulos_switcher = getattr(self, "_diaulos_switcher", None)
        if (
            payload.get("switcher_intent", False)
            and payload.get("switcher_generation")
            == self._diaulos_switcher_presentation_generation()
            and diaulos_switcher is not None
            and getattr(diaulos_switcher, "visible", False)
            and diaulos_switcher.accepts_dictation()
        ):
            # Preview text may narrow the switcher's filter box, but must never
            # be injected as final output (see dd0e0f62).
            if self._last_preview_text:
                logger.warning(
                    "Final transcription failed — filtering Diauloi from preview text"
                )
                diaulos_switcher.set_dictation_filter(self._last_preview_text)
            else:
                diaulos_switcher.show_error(
                    payload.get("error") or "No speech recognized"
                )
            if self._overlay is not None:
                self._overlay.hide()
            self._resume_handsfree_after_hold()
            return
        error_text = payload.get("error") or "Error — try again"
        logger.error("Transcription failed — no text injected: %s", error_text)
        if self._overlay is not None:
            self._overlay.hide()
        if not self._resume_handsfree_after_hold() and self._menubar is not None:
            self._menubar.set_status_text(error_text)

    def parallelTranscriptionFailed_(self, payload: dict) -> None:
        """Main thread: handle failure on the parallel insert lane."""
        if payload["token"] != self._parallel_insert_token:
            return
        error_text = payload.get("error") or "Error — try again"
        logger.error("Parallel transcription failed — no text injected: %s", error_text)
        if not self._resume_handsfree_after_hold() and self._menubar is not None:
            self._menubar.set_status_text(error_text)

    def hideOverlayAfterInject_(self, timer) -> None:
        """Hide the overlay after briefly showing the final transcription."""
        if self._overlay is not None:
            self._overlay.hide()

    def _last_command_overlay_snapshot(self) -> tuple[str, str] | None:
        """Return the most recent assistant overlay content, including failures."""
        utterance = getattr(self, "_last_command_utterance", "")
        response = getattr(self, "_last_command_response", "")
        if self._command_client is not None:
            pending_snapshot_getter = getattr(
                self._command_client, "pending_approval_snapshot", None
            )
            pending_snapshot = (
                pending_snapshot_getter()
                if callable(pending_snapshot_getter)
                else None
            )
            if isinstance(pending_snapshot, dict):
                pending_utterance = pending_snapshot.get("utterance")
                pending_base = pending_snapshot.get("base_response")
                approval_request = pending_snapshot.get("approval_request") or {}
                if (
                    isinstance(pending_utterance, str)
                    and isinstance(pending_base, str)
                    and isinstance(approval_request, dict)
                ):
                    message = self._approval_overlay_message(approval_request)
                    overlay_response = (
                        f"{pending_base}\n\n{message}"
                        if pending_base and message
                        else (message or pending_base)
                    )
                    return pending_utterance, overlay_response
            client_snapshot_getter = getattr(self._command_client, "last_overlay_snapshot", None)
            client_snapshot = (
                client_snapshot_getter()
                if callable(client_snapshot_getter)
                else None
            )
            if (
                isinstance(client_snapshot, tuple)
                and len(client_snapshot) == 2
                and all(isinstance(part, str) for part in client_snapshot)
            ):
                hist_utterance, hist_response = client_snapshot
                if (
                    utterance
                    and response
                    and hist_utterance == utterance
                    and len(response) >= len(hist_response)
                ):
                    return utterance, response
                return hist_utterance, hist_response
            history = self._command_client.history
            if history:
                hist_utterance, hist_response = history[-1]
                if (
                    utterance
                    and response
                    and hist_utterance == utterance
                    and len(response) >= len(hist_response)
                ):
                    return utterance, response
                return hist_utterance, hist_response
        if utterance and response:
            return utterance, response
        return None

    def _current_command_overlay_body(self) -> str:
        """Return the best available live body for the current command turn."""
        streaming = getattr(self, "_command_streaming_text", "")
        if streaming:
            return streaming
        return getattr(self, "_last_command_response", "")

    def _approval_overlay_message(self, request: dict) -> str:
        """Return a user-facing approval card with the current key contract."""
        hint = "Enter to run  ·  Delete to cancel  ·  speak or type to revise"
        raw_message = request.get("message", "Approval needed")
        message = raw_message if isinstance(raw_message, str) else str(raw_message)
        if not message:
            return f"Approval needed\n{hint}"

        reason = request.get("reason")
        reason = reason.strip() if isinstance(reason, str) else None
        cwd = request.get("cwd")
        cwd = cwd.strip() if isinstance(cwd, str) else None

        argv = request.get("argv")
        command = ""
        if isinstance(argv, list) and all(isinstance(part, str) for part in argv):
            command = shlex.join(argv)

        for line in message.splitlines():
            stripped = line.strip()
            if (
                not stripped
                or stripped == "Approval needed"
                or ("Enter to run" in stripped and "Delete to cancel" in stripped)
            ):
                continue
            if stripped.startswith("reason:"):
                if reason is None:
                    reason = stripped.removeprefix("reason:").strip()
                continue
            if stripped.startswith("cwd:"):
                if cwd is None:
                    cwd = stripped.removeprefix("cwd:").strip()
                continue
            if not command:
                command = stripped

        if not command and message.strip() != "Approval needed":
            command = message.strip()

        lines = ["Approval needed", hint]
        if command:
            lines.extend(["", command])
        metadata = []
        if reason:
            metadata.append(f"reason: {reason}")
        if cwd:
            metadata.append(f"cwd: {cwd}")
        if metadata:
            lines.extend(["", *metadata])
        return "\n".join(lines)

    def _compose_pending_approval_overlay_body(self, *, approved: bool = False) -> str:
        """Layer approval state over the live command transcript without replacing it."""
        base = self._current_command_overlay_body()
        if approved:
            marker = "[approved]"
        else:
            request = getattr(self, "_pending_command_approval_request", None) or {}
            marker = self._approval_overlay_message(request)
        if base and marker:
            body = f"{base.rstrip('\n')}\n\n{marker}"
            if approved:
                return body + "\n\n"
            return body
        return marker or base

    def _recallLastResponse_(self, payload) -> None:
        """Main thread: recall the last command/response from history."""
        if payload["token"] != self._transcription_token:
            return
        self._transcribing = False
        if self._overlay is not None:
            self._overlay.hide()
        if self._glow is not None:
            self._glow.hide()

        snapshot = self._last_command_overlay_snapshot()
        if snapshot is not None:
            last_utterance, last_response = snapshot
            logger.info("Recalling last response: %r", last_utterance[:50])
            if self._command_overlay is not None:
                self._sync_command_overlay_brightness(immediate=True)
                self._show_command_overlay(
                    start_thinking_timer=False,
                    initial_utterance=last_utterance,
                    initial_response=_command_overlay_recall_preview(last_response),
                )
                self._command_overlay.finish()
                self._detector.command_overlay_active = True
                logger.info("command_overlay_active -> True (shift recall)")
            if self._menubar is not None:
                self._menubar.set_status_text("Ready — hold spacebar")
            return

        logger.info("No history to recall")
        if self._menubar is not None:
            self._menubar.set_status_text("Ready — hold spacebar")

    def _sync_command_overlay_brightness(self, immediate: bool = False) -> None:
        command_overlay = self._command_overlay
        if command_overlay is None or self._glow is None:
            return
        overlay_state = getattr(command_overlay, "__dict__", None)
        compositor = (
            overlay_state.get("_fullscreen_compositor")
            if isinstance(overlay_state, dict)
            else getattr(command_overlay, "_fullscreen_compositor", None)
        )
        if compositor is not None:
            return
        command_overlay.set_brightness(
            getattr(self._glow, "_brightness", 0.0),
            immediate=immediate,
        )

    def _set_command_overlay_recording_load_shed(self, active: bool) -> None:
        command_overlay = getattr(self, "_command_overlay", None)
        if (
            command_overlay is None
            or not hasattr(command_overlay, "set_recording_load_shed")
        ):
            return
        if active:
            timer = getattr(self, "_command_overlay_load_shed_release_timer", None)
            if timer is not None:
                timer.invalidate()
                self._command_overlay_load_shed_release_timer = None
        command_overlay.set_recording_load_shed(active)

    def _release_command_overlay_recording_load_shed(self, delay: float = 0.0) -> None:
        timer = getattr(self, "_command_overlay_load_shed_release_timer", None)
        if timer is not None:
            timer.invalidate()
            self._command_overlay_load_shed_release_timer = None
        if delay <= 0:
            self._set_command_overlay_recording_load_shed(False)
            return
        self._command_overlay_load_shed_release_timer = (
            NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
                delay,
                self,
                "releaseCommandOverlayRecordingLoadShed:",
                None,
                False,
            )
        )

    def releaseCommandOverlayRecordingLoadShed_(self, timer) -> None:
        self._command_overlay_load_shed_release_timer = None
        self._set_command_overlay_recording_load_shed(False)

    def _resetStatusAfterCancel_(self, timer) -> None:
        """Reset menubar status after a cancel."""
        if self._menubar is not None and not self._transcribing:
            self._menubar.set_status_text("Ready — hold spacebar")

    # ── tray ───────────────────────────────────────────────

    def _tray_transcribe_worker(self, wav_bytes: bytes, token: int, *, capture_id=None) -> None:
        """Background thread: transcribe audio, then enter tray on main thread."""
        inference_epoch = self._current_inference_epoch()
        release_cutover = getattr(self, "_preview_cancelled_on_release", False)

        self._wait_for_preview_finalization(release_cutover=release_cutover)

        if (getattr(self, "_inference_control", None) is not None
                and token != self._transcription_token):
            return
        history = {}
        try:
            text = self._transcribe_with_history(wav_bytes, capture_id=capture_id, release_cutover=release_cutover,
                                                 history_ref=history, inference_epoch=inference_epoch)
        except Exception as exc:
            logger.exception("Tray transcription failed")
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "trayTranscriptionFailed:",
                {"token": token, "error": str(exc)},
                False,
            )
            return

        self.performSelectorOnMainThread_withObject_waitUntilDone_(
            "trayTranscriptionComplete:",
            {"token": token, "text": text, **({"history": history} if history else {})},
            False,
        )

    def trayTranscriptionComplete_(self, payload: dict) -> None:
        """Main thread: transcription done — enter tray with the text."""
        if payload["token"] != self._transcription_token:
            logger.info("Discarding stale tray transcription (token %d)", payload["token"])
            self._record_history_delivery(payload.get("history"), "delivery_skipped_stale")
            return
        self._transcribing = False
        text = payload["text"]
        if not text:
            logger.info("Tray transcription returned empty — dismissing")
            if self._overlay is not None:
                self._overlay.hide()
            if self._glow is not None:
                self._glow.hide()
            self._tray_active = False
            self._detector.tray_active = False
            if self._menubar is not None:
                self._menubar.set_status_text("Ready — hold spacebar")
            return
        self._enter_tray(text)
        self._record_history_delivery(payload.get("history"), "saved_to_tray")

    def trayTranscriptionFailed_(self, payload: dict) -> None:
        """Main thread: tray transcription failed without promoting preview text."""
        if payload["token"] != self._transcription_token:
            return
        self._transcribing = False
        error_text = payload.get("error") or "Error — try again"
        logger.error("Tray transcription failed — no text: %s", error_text)
        if self._overlay is not None:
            self._overlay.hide()
        if self._glow is not None:
            self._glow.hide()
        self._tray_active = False
        self._detector.tray_active = False
        if self._menubar is not None:
            self._menubar.set_status_text(error_text)

    def _enter_tray(self, text: str) -> None:
        """Enter the tray with new text, pushing it onto the stack."""
        self._add_tray_entry(text, owner="user", activate=True)

    def _coerce_tray_entry(self, entry: TrayEntry | str) -> TrayEntry:
        if isinstance(entry, TrayEntry):
            return entry
        return TrayEntry(text=str(entry))

    def _get_tray_entry(self, index: int) -> TrayEntry:
        entry = self._coerce_tray_entry(self._tray_stack[index])
        self._tray_stack[index] = entry
        return entry

    def _acknowledge_tray_entry(self, index: int) -> None:
        if index < 0 or index >= len(self._tray_stack):
            return
        entry = self._get_tray_entry(index)
        if entry.owner == "assistant" and not entry.acknowledged:
            entry.acknowledged = True
            self._mirror_tray_entry_acknowledged(entry)

    def _mirror_tray_entry_acknowledged(self, entry: TrayEntry) -> None:
        surface_id = getattr(entry, "coordination_surface_id", "")
        if not surface_id:
            return
        surface = self._coordination_stack.find_by_id(surface_id)
        if surface is not None:
            surface.acknowledged = entry.acknowledged

    def _focus_surface_for_tray_entry(self, entry: TrayEntry) -> None:
        surface_id = getattr(entry, "coordination_surface_id", "")
        if surface_id:
            self._coordination_stack.focus_by_id(surface_id)

    def _remove_surface_for_tray_entry(self, entry: TrayEntry) -> None:
        surface_id = getattr(entry, "coordination_surface_id", "")
        if surface_id:
            self._coordination_stack.remove_by_id(surface_id)

    def _add_surface(
        self,
        surface: SurfaceEntry,
        *,
        activate: bool = True,
        position: str = "top",
    ) -> SurfaceEntry:
        """Push a typed coordination surface into the stack.

        This is the new primary entry point for adding surfaces. Legacy
        text entries should use _add_tray_entry which delegates here.

        During migration, legacy tray mutators mirror focus, acknowledgement,
        and removals onto their paired typed surfaces when a pair exists.
        """
        if position == "priority":
            self._coordination_stack.push_by_priority(surface)
        else:
            self._coordination_stack.push(surface, to_top=(position == "top"))
        if activate:
            self._coordination_stack.activate()
            self._coordination_stack.focus_by_id(surface.surface_id)
        return surface

    def _add_diaulos_card_to_stack(
        self,
        record: dict,
        *,
        activate: bool = True,
        position: str = "top",
    ) -> SurfaceEntry:
        """Add a read-only Diaulos identity card to the visible stack."""
        surface = diaulos_surface_from_record(record)
        text = self._coordination_stack.expanded_view(surface)
        entry = TrayEntry(
            text=text,
            owner="user",
            acknowledged=True,
            kind="diaulos_card",
            metadata={
                "surface_kind": SurfaceKind.DIAULOS.value,
                "diaulos": surface.payload.get("diaulos", ""),
                "diaulos_id": surface.payload.get("diaulos_id", ""),
                "topos": surface.payload.get("topos", ""),
            },
            coordination_surface_id=surface.surface_id,
        )

        if position == "bottom":
            had_entries = bool(self._tray_stack)
            self._tray_stack.insert(0, entry)
            if activate or not had_entries:
                self._tray_index = 0
            elif self._tray_active:
                self._tray_index += 1
        else:
            self._tray_stack.append(entry)
            if activate or not self._tray_active:
                self._tray_index = len(self._tray_stack) - 1

        self._add_surface(surface, activate=activate, position=position)

        if activate:
            self._tray_deck = _TRAY_DECK_COORDINATION
            self._tray_active = True
            self._detector.tray_active = True
            if self._glow is not None:
                if hasattr(self._glow, "show_tray_dim"):
                    self._glow.show_tray_dim()
                else:
                    self._glow.hide()
            self._show_tray_current()

        return surface

    def _add_tray_entry(
        self,
        text: str,
        *,
        owner: str = "user",
        activate: bool = True,
        position: str = "top",
        acknowledged: bool | None = None,
        kind: str = "tray",
        metadata: dict[str, object] | None = None,
    ) -> TrayEntry:
        entry = TrayEntry(
            text=text,
            owner=owner,
            acknowledged=(owner != "assistant") if acknowledged is None else acknowledged,
            kind=kind,
            metadata=dict(metadata or {}),
        )
        surface = text_surface_from_str(text, owner=owner)
        entry.coordination_surface_id = surface.surface_id

        if position == "bottom":
            had_entries = bool(self._tray_stack)
            self._tray_stack.insert(0, entry)
            if activate or not had_entries:
                self._tray_index = 0
            elif self._tray_active:
                self._tray_index += 1
        else:
            self._tray_stack.append(entry)
            if activate or not self._tray_active:
                self._tray_index = len(self._tray_stack) - 1

        # Dual-write: also push to typed coordination stack
        self._add_surface(
            surface,
            activate=activate,
            position=position,
        )

        if activate:
            self._tray_deck = self._tray_entry_deck(entry)
            self._tray_active = True
            self._detector.tray_active = True
            logger.info(
                "Entering tray (entries=%d index=%d text_len=%d)",
                len(self._tray_stack),
                self._tray_index,
                len(text),
            )

            if self._glow is not None:
                if hasattr(self._glow, "show_tray_dim"):
                    self._glow.show_tray_dim()
                else:
                    self._glow.hide()

            self._show_tray_current()

        return entry

    def _add_directive_inbox_json_to_stack(
        self,
        inbox_json: str,
        *,
        activate: bool = False,
    ) -> dict:
        """Add canonical directive inbox JSON entries to the tray stack as pressure."""
        entries = directive_inbox_json_to_tray_entries(inbox_json)
        for entry in entries:
            self._add_tray_entry(
                entry.text,
                owner=entry.owner,
                activate=activate,
                acknowledged=entry.acknowledged,
                kind=entry.kind,
                metadata=entry.metadata,
            )
        return {
            "status": "added",
            "stack_size": len(self._tray_stack),
            "entry_count": len(entries),
        }

    def _show_operator_ping_tokens_from_events(
        self,
        events: list[dict],
        *,
        stack_body_frame: tuple[float, float, float, float],
        summon_stack_body: bool = False,
    ) -> list:
        """Project backend ping events into ephemeral overlay visuals.

        This does not add tray entries, focus CoordinationStack rows, clear
        pings, or route to panes. It only hands renderer-neutral token visuals
        to the overlay when that surface is present.
        """
        tokens = derive_operator_ping_tokens(events, stack=self._coordination_stack)
        visuals = layout_operator_ping_token_visuals(
            tokens,
            stack_body_frame=stack_body_frame,
            stack=self._coordination_stack,
        )
        overlay = getattr(self, "_overlay", None)
        if visuals and summon_stack_body and not getattr(self, "_tray_active", False):
            shell_presenter = getattr(overlay, "show_stack_body_shell", None)
            if callable(shell_presenter):
                shell_presenter(owner="source")
        presenter = getattr(overlay, "show_operator_ping_token_visuals", None)
        if callable(presenter):
            presenter(visuals)
        return visuals

    def _operator_ping_token_smoke_frame(self) -> tuple[float, float, float, float]:
        """Approximate the preview overlay body for token-only visual smoke."""
        return (220.0, 220.0, 600.0, 80.0)

    def _operator_ping_token_body_frame(self) -> tuple[float, float, float, float]:
        """Use the live preview body frame when the overlay can report one."""
        overlay = getattr(self, "_overlay", None)
        frame_provider = getattr(overlay, "operator_ping_token_body_frame", None)
        if callable(frame_provider):
            try:
                frame = frame_provider()
                if isinstance(frame, (tuple, list)) and len(frame) == 4:
                    return tuple(float(value) for value in frame)
            except Exception:
                logger.debug("Failed to read live operator ping token frame", exc_info=True)
        return self._operator_ping_token_smoke_frame()

    def _show_operator_ping_tokens_from_event_log(
        self,
        event_log_path: str,
        *,
        stack_body_frame: tuple[float, float, float, float],
        summon_stack_body: bool = False,
    ) -> list:
        events = load_operator_ping_events_from_jsonl(event_log_path)
        return self._show_operator_ping_tokens_from_events(
            events,
            stack_body_frame=stack_body_frame,
            summon_stack_body=summon_stack_body,
        )

    def _refresh_operator_ping_tokens_from_configured_event_log(
        self,
        *,
        stack_body_frame: tuple[float, float, float, float] | None = None,
        update_status: bool = True,
        summon_stack_body: bool = False,
    ) -> bool:
        event_log_path = os.environ.get("SPOKE_OPERATOR_PING_EVENTS_PATH", "").strip()
        if not event_log_path:
            return False
        try:
            visuals = self._show_operator_ping_tokens_from_event_log(
                event_log_path,
                stack_body_frame=stack_body_frame or self._operator_ping_token_body_frame(),
                summon_stack_body=summon_stack_body,
            )
        except (OSError, ValueError) as exc:
            logger.warning("Chairside ping token event log unreadable: %s", exc)
            if update_status and self._menubar is not None:
                self._menubar.set_status_text("Chairside ping token event log unreadable")
            return False
        if not visuals:
            return False
        if update_status and self._menubar is not None:
            self._menubar.set_status_text("Chairside ping token event log")
        return True

    def _maybe_show_operator_ping_token_smoke(self) -> bool:
        """Show a sample Chairside token when explicit smoke env is enabled."""
        stack_body_frame = self._operator_ping_token_smoke_frame()
        if self._refresh_operator_ping_tokens_from_configured_event_log(
            stack_body_frame=stack_body_frame,
            summon_stack_body=True,
        ):
            return True

        value = os.environ.get("SPOKE_OPERATOR_PING_TOKEN_SMOKE", "")
        if value in {"", "0", "false", "False", "no", "off"}:
            return False

        event = {
            "kind": "operator_ping.created",
            "event_id": "epistaxis.event.v1:operator_ping.created:spoke:chairside-smoke",
            "source_tool": "epistaxis ping-operator",
            "operator_ping": {
                "ping_id": "chairside-smoke",
                "created_at": datetime.now(timezone.utc)
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z"),
                "diaulos": "Chairside Sparkwright",
                "message": os.environ.get(
                    "SPOKE_OPERATOR_PING_TOKEN_SMOKE_MESSAGE",
                    "Chairside visible token smoke",
                ),
                "reason_token": os.environ.get(
                    "SPOKE_OPERATOR_PING_TOKEN_SMOKE_REASON_TOKEN",
                    "smoke",
                ),
            },
        }
        self._show_operator_ping_tokens_from_events(
            [event],
            stack_body_frame=stack_body_frame,
            summon_stack_body=True,
        )
        if self._menubar is not None:
            self._menubar.set_status_text("Chairside ping token smoke")
        return True

    def _maybe_show_diaulos_card_smoke(self) -> bool:
        """Seat a sample read-only Diaulos card when explicit smoke env is enabled."""
        value = os.environ.get("SPOKE_DIAULOS_CARD_SMOKE", "")
        if value in {"", "0", "false", "False", "no", "off"}:
            return False

        self._add_diaulos_card_to_stack(
            {
                "diaulos": os.environ.get(
                    "SPOKE_DIAULOS_CARD_SMOKE_DIAULOS",
                    "chairside-sparkwright",
                ),
                "diaulos_id": os.environ.get(
                    "SPOKE_DIAULOS_CARD_SMOKE_ID",
                    "dia-f054023f-d93b-485c-af0c-942698434d11",
                ),
                "display_name": os.environ.get(
                    "SPOKE_DIAULOS_CARD_SMOKE_DISPLAY",
                    "Chairside Sparkwright",
                ),
                "topos": os.environ.get(
                    "SPOKE_DIAULOS_CARD_SMOKE_TOPOS",
                    "projects/spoke/topoi/codex-diaulos-card-carrying-bastards-0524.md",
                ),
                "source_topoi": [
                    os.environ.get(
                        "SPOKE_DIAULOS_CARD_SMOKE_SOURCE_TOPOS",
                        "projects/spoke/epistaxis.md#codex-diaulos-stack-current-main-graft-0523",
                    )
                ],
                "custody_refs": [
                    os.environ.get(
                        "SPOKE_DIAULOS_CARD_SMOKE_TOPOS",
                        "projects/spoke/topoi/codex-diaulos-card-carrying-bastards-0524.md",
                    )
                ],
                "warnings": [
                    os.environ.get(
                        "SPOKE_DIAULOS_CARD_SMOKE_WARNING",
                        "current_topos_not_registry_source_topos",
                    )
                ],
                "status": os.environ.get("SPOKE_DIAULOS_CARD_SMOKE_STATUS", "Κίνησις"),
                "summary": os.environ.get(
                    "SPOKE_DIAULOS_CARD_SMOKE_SUMMARY",
                    "Read-only Diaulos card smoke; no authority routing or writeback.",
                ),
                "refs": {
                    "topoi": [
                        os.environ.get(
                            "SPOKE_DIAULOS_CARD_SMOKE_TOPOS",
                            "projects/spoke/topoi/codex-diaulos-card-carrying-bastards-0524.md",
                        )
                    ],
                    "metadosis": [
                        "metadosis/source-signed-diaulos-switchboard_2026-05-20.md"
                    ],
                },
            },
            activate=True,
        )
        if self._menubar is not None:
            self._menubar.set_status_text("Diaulos card smoke")
        return True

    def _tray_entry_deck(self, entry: TrayEntry | str) -> str:
        """Return the user-visible tray deck for a legacy stack entry."""
        if not isinstance(entry, TrayEntry):
            return _TRAY_DECK_TEXT
        if entry.owner == "directive" or entry.kind in _COORDINATION_TRAY_KINDS:
            return _TRAY_DECK_COORDINATION
        surface_kind = entry.metadata.get("surface_kind")
        if surface_kind and surface_kind != SurfaceKind.TEXT.value:
            return _TRAY_DECK_COORDINATION
        return _TRAY_DECK_TEXT

    def _active_tray_deck(self) -> str:
        deck = getattr(self, "_tray_deck", _TRAY_DECK_TEXT)
        if deck not in _TRAY_DECKS:
            return _TRAY_DECK_TEXT
        return deck

    def _tray_indices_for_deck(self, deck: str | None = None) -> list[int]:
        active_deck = deck or self._active_tray_deck()
        return [
            index
            for index, entry in enumerate(self._tray_stack)
            if self._tray_entry_deck(entry) == active_deck
        ]

    def _nearest_tray_index_for_deck(self, deck: str | None = None) -> int | None:
        indices = self._tray_indices_for_deck(deck)
        if not indices:
            return None
        current = min(max(getattr(self, "_tray_index", 0), 0), len(self._tray_stack) - 1)
        if current in indices:
            return current
        older = [index for index in indices if index < current]
        if older:
            return older[-1]
        return indices[-1]

    def _latest_tray_index_for_deck(self, deck: str | None = None) -> int | None:
        indices = self._tray_indices_for_deck(deck)
        if not indices:
            return None
        return indices[-1]

    def _coerce_tray_index_to_active_deck(self) -> bool:
        if not self._tray_stack:
            return False
        deck = self._active_tray_deck()
        if self._tray_entry_deck(self._tray_stack[self._tray_index]) == deck:
            return True
        nearest = self._nearest_tray_index_for_deck(deck)
        if nearest is None:
            return False
        self._tray_index = nearest
        return True

    def _tray_switch_deck(self) -> None:
        """Rock the visible tray between text history and coordination stack."""
        current_deck = self._active_tray_deck()
        target_deck = (
            _TRAY_DECK_COORDINATION
            if current_deck == _TRAY_DECK_TEXT
            else _TRAY_DECK_TEXT
        )
        target_index = self._latest_tray_index_for_deck(target_deck)
        if target_index is None:
            if self._menubar is not None:
                label = "Coordination stack" if target_deck == _TRAY_DECK_COORDINATION else "Tray"
                self._menubar.set_status_text(f"{label} empty")
            return
        self._tray_deck = target_deck
        self._tray_index = target_index
        self._tray_active = True
        self._detector.tray_active = True
        logger.info("Tray deck switch -> %s index=%d", target_deck, target_index)
        self._show_tray_current(acknowledge=True)

    def _toggle_diaulos_switcher(self) -> None:
        """Open or close the voice-native live Diaulos switcher."""
        self._prepare_diaulos_switcher()
        host = self._diaulos_switcher
        host._on_close = self._dismiss_monitor_windows
        if host.visible:
            self._dismiss_monitor_windows()
        else:
            previous, focus = self._replace_popup(host)
            host.show(previous_app=previous, previous_focus=focus)

    def _prepare_diaulos_switcher(self) -> None:
        """Construct and prime the Teleporter outside the user gesture path."""
        if self._diaulos_switcher is None:
            from .diaulos_switcher_overlay import DiaulosSwitcherOverlay

            self._diaulos_switcher = (
                DiaulosSwitcherOverlay.alloc().initWithDelegate_(self)
            )
        self._diaulos_switcher.prewarm()

    def _tray_entry_allows_text_action(self, entry: TrayEntry | str) -> bool:
        """Return whether a tray entry can be pasted or sent as plain text."""
        return self._tray_entry_deck(entry) == _TRAY_DECK_TEXT

    def _deny_read_only_stack_action(self) -> None:
        logger.info("Read-only Stack entry ignored text action")
        if self._menubar is not None:
            self._menubar.set_status_text("Stack entry is read-only")

    def _show_tray_current(self, *, acknowledge: bool = False) -> None:
        """Update the tray overlay to display the current stack entry."""
        if not self._tray_stack:
            self._dismiss_tray()
            return
        # Defensive bounds clamp
        if self._tray_index >= len(self._tray_stack):
            self._tray_index = len(self._tray_stack) - 1
        if not self._coerce_tray_index_to_active_deck():
            self._dismiss_tray()
            return
        if acknowledge:
            self._acknowledge_tray_entry(self._tray_index)
        entry = self._get_tray_entry(self._tray_index)
        self._focus_surface_for_tray_entry(entry)
        text = entry.text
        # Set recovery_text for compatibility with existing dismiss/cleanup
        self._recovery_text = text
        self._recovery_clipboard_state = "idle"
        if self._overlay is not None:
            self._overlay.show_tray(text, owner=entry.display_owner)
            self._maybe_show_operator_ping_token_smoke()
        if self._menubar is not None:
            indices = self._tray_indices_for_deck()
            deck_pos = indices.index(self._tray_index) + 1 if self._tray_index in indices else 1
            label = "Stack" if self._active_tray_deck() == _TRAY_DECK_COORDINATION else "Tray"
            self._menubar.set_status_text(f"{label} [{deck_pos}/{len(indices)}]")

    def _dismiss_tray(self) -> None:
        """Dismiss the tray overlay. Stack is preserved for re-entry."""
        logger.info(
            "Dismissing tray (entries=%d index=%d recovery_active=%s)",
            len(self._tray_stack),
            self._tray_index,
            getattr(self, "_recovery_text", None) is not None,
        )
        self._tray_active = False
        self._detector.tray_active = False
        if self._glow is not None:
            self._glow.hide()
        self._cancel_recovery()
        if self._menubar is not None:
            self._menubar.set_status_text("Ready — hold spacebar")

    def _on_tray_shift_tap(self) -> None:
        """Shift tap (no spacebar) during tray = dismiss."""
        if self._tray_active:
            logger.info("Shift tap during tray — dismiss")
            self._acknowledge_tray_entry(self._tray_index)
            self._dismiss_tray()

    def _toggle_command_overlay(self) -> None:
        """Toggle command overlay visibility."""
        if self._command_client is None:
            return
        overlay_visible = (
            self._command_overlay is not None
            and getattr(self._command_overlay, '_visible', False)
        )
        try:
            trace_snapshot = self._last_command_overlay_snapshot()
        except Exception:
            trace_snapshot = None
        record_command_overlay_trace(
            "delegate.toggle.begin",
            overlay_visible=overlay_visible,
            detector_active=bool(
                getattr(self._detector, "command_overlay_active", False)
            ),
            pending_approval=bool(
                getattr(self, "_pending_command_approval_active", False)
            ),
            transcribing=bool(getattr(self, "_transcribing", False)),
            has_snapshot=trace_snapshot is not None,
        )
        if overlay_visible:
            logger.info("Double-tap Enter — dismissing command overlay")
            self._dismiss_command_overlay()
            self._detector.command_overlay_active = False
            record_command_overlay_trace("delegate.toggle.dismiss")
        elif (
            getattr(self, "_pending_command_approval_active", False)
            and self._command_overlay is not None
        ):
            utterance = getattr(self, "_last_command_utterance", "")
            pending_body = self._compose_pending_approval_overlay_body()
            logger.info("Double-tap Enter — re-showing pending approval overlay")
            try:
                self._sync_command_overlay_brightness(immediate=True)
                self._show_command_overlay(
                    start_thinking_timer=False,
                    initial_utterance=utterance,
                    initial_response=pending_body,
                )
                self._command_overlay.finish()
                self._detector.command_overlay_active = True
            except Exception:
                logger.exception("Restore pending approval overlay failed")
        elif self._transcribing and self._command_overlay is not None:
            # Generation still in progress — re-show with accumulated text.
            utterance = getattr(self, "_last_command_utterance", "")
            streaming = getattr(self, "_command_streaming_text", "")
            logger.info(
                "Double-tap Enter — resuming in-progress overlay (%d chars so far)",
                len(streaming),
            )
            try:
                self._sync_command_overlay_brightness(immediate=True)
                self._show_command_overlay(
                    preserve_thinking_timer=True,
                    initial_utterance=utterance,
                    initial_response=streaming,
                )
                self._command_overlay.invert_thinking_timer()
                self._detector.command_overlay_active = True
            except Exception:
                logger.exception("Resume overlay failed")
        elif (
            self._command_client is not None
            and self._command_overlay is not None
        ):
            pending_snapshot_getter = getattr(
                self._command_client, "pending_approval_snapshot", None
            )
            snapshot = (
                pending_snapshot_getter()
                if callable(pending_snapshot_getter)
                else None
            )
            if isinstance(snapshot, dict):
                utterance = snapshot.get("utterance", "")
                base_response = snapshot.get("base_response", "")
                approval_request = snapshot.get("approval_request") or {}
                self._pending_command_approval_active = True
                self._pending_command_approval_request = approval_request
                self._last_command_utterance = utterance
                self._command_streaming_text = base_response
                logger.info("Double-tap Enter — restoring durable pending approval overlay")
                try:
                    self._sync_command_overlay_brightness(immediate=True)
                    self._show_command_overlay(
                        start_thinking_timer=False,
                        initial_utterance=utterance,
                        initial_response=self._compose_pending_approval_overlay_body(),
                    )
                    self._command_overlay.finish()
                    self._detector.approval_active = True
                    self._detector.command_overlay_active = True
                except Exception:
                    logger.exception("Restore durable pending approval overlay failed")
                return
            snapshot = self._last_command_overlay_snapshot()
            if snapshot is not None:
                last_utterance, last_response = snapshot
                logger.info("Double-tap Enter — recalling last response")
                if self._command_overlay is not None:
                    try:
                        self._sync_command_overlay_brightness(immediate=True)
                        self._show_command_overlay(
                            start_thinking_timer=False,
                            initial_utterance=last_utterance,
                            initial_response=_command_overlay_recall_preview(last_response),
                        )
                        self._command_overlay.finish()
                        self._detector.command_overlay_active = True
                        record_command_overlay_trace("delegate.toggle.recall")
                    except Exception:
                        logger.exception("Recall overlay failed")
                        record_command_overlay_trace("delegate.toggle.recall_failed")
            else:
                record_command_overlay_trace("delegate.toggle.no_snapshot")
        else:
            logger.info("Double-tap Enter — no assistant overlay snapshot to recall")

    def _on_audio_shift_tap(self) -> None:
        """Shift tap while idle toggles current TTS audibility."""
        if self._tray_active:
            return
        tts = getattr(self, "_tts_client", None)
        if tts is None:
            return
        audible = tts.toggle_audio()
        logger.info("Idle shift tap — audio target now %s", "on" if audible else "off")
        if self._menubar is not None:
            self._menubar.set_status_text("Audio on" if audible else "Audio muted")

    def _on_tray_navigate_up(self) -> None:
        """Spacebar held + shift tapped during tray = navigate up (more recent)."""
        if self._tray_active:
            logger.info("Shift tap during hold — navigate up")
            self._tray_navigate_up()

    def _on_tray_enter_pressed(self) -> None:
        """Legacy tray Enter hook retained as a no-op safety shim."""
        if self._tray_active:
            logger.info("Enter during tray — ignored (space-rooted contract)")

    def _on_tray_delete_gesture(self) -> None:
        """Shift held + double-tap spacebar = delete current tray entry."""
        if self._tray_active:
            logger.info("Double-tap delete during tray")
            self._tray_delete_current()

    def _tray_cycle(self) -> None:
        """Cycle to the next tray entry, wrapping at the edges."""
        if not self._tray_active:
            return
        indices = self._tray_indices_for_deck()
        if len(indices) < 2:
            return
        current_pos = indices.index(self._tray_index) if self._tray_index in indices else len(indices) - 1
        self._tray_index = indices[(current_pos - 1) % len(indices)]
        self._show_tray_current()

    def _tray_navigate_up(self) -> None:
        """Navigate up toward more recent entries. Stop at top."""
        if not self._tray_active:
            return
        indices = self._tray_indices_for_deck()
        if not indices:
            self._dismiss_tray()
            return
        if self._tray_index not in indices:
            self._tray_index = indices[-1]
            self._show_tray_current(acknowledge=True)
            return
        current_pos = indices.index(self._tray_index)
        if current_pos >= len(indices) - 1:
            # Already at the top — stay put (don't dismiss mid-hold)
            return
        self._tray_index = indices[current_pos + 1]
        self._show_tray_current(acknowledge=True)

    def _tray_navigate_down(self) -> None:
        """Navigate down toward older entries. Stop at bottom."""
        if not self._tray_active:
            return
        indices = self._tray_indices_for_deck()
        if not indices:
            self._dismiss_tray()
            return
        if self._tray_index not in indices:
            self._tray_index = indices[-1]
            self._show_tray_current(acknowledge=True)
            return
        current_pos = indices.index(self._tray_index)
        if current_pos > 0:
            self._tray_index = indices[current_pos - 1]
            self._show_tray_current(acknowledge=True)

    def _tray_delete_current(self) -> None:
        """Delete the currently displayed tray entry."""
        if not self._tray_active or not self._tray_stack:
            return
        entry = self._get_tray_entry(self._tray_index)
        self._remove_surface_for_tray_entry(entry)
        del self._tray_stack[self._tray_index]
        if not self._tray_stack:
            self._dismiss_tray()
            return
        # Adjust index: stay at same position or move up if we were at the end
        if self._tray_index >= len(self._tray_stack):
            self._tray_index = len(self._tray_stack) - 1
        if self._nearest_tray_index_for_deck() is None:
            replacement_deck = (
                _TRAY_DECK_TEXT
                if self._active_tray_deck() == _TRAY_DECK_COORDINATION
                else _TRAY_DECK_COORDINATION
            )
            if self._nearest_tray_index_for_deck(replacement_deck) is not None:
                self._tray_deck = replacement_deck
        self._show_tray_current(acknowledge=True)

    def _tray_insert_current(self) -> None:
        """Insert the current tray entry at cursor and consume it."""
        if not self._tray_active or not self._tray_stack:
            return
        entry = self._get_tray_entry(self._tray_index)
        if not self._tray_entry_allows_text_action(entry):
            self._deny_read_only_stack_action()
            return
        text = entry.text

        # Dismiss tray first, then inject. Dismissing before inject ensures
        # the tray overlay doesn't interfere with focus on the target app.
        self._tray_active = False
        self._detector.tray_active = False

        # Remove consumed entry from stack
        self._remove_surface_for_tray_entry(entry)
        del self._tray_stack[self._tray_index]
        if self._tray_index >= len(self._tray_stack) and self._tray_stack:
            self._tray_index = len(self._tray_stack) - 1

        if self._glow is not None:
            self._glow.hide()
        self._cancel_recovery()
        if self._overlay is not None:
            self._overlay.hide()

        # Small delay to let focus settle after overlay dismissal,
        # then inject the text
        self._tray_pending_inject = text
        from Foundation import NSTimer
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            0.05, self, "trayInjectDelayed:", None, False
        )

    def trayInjectDelayed_(self, timer) -> None:
        """Inject tray text after a short delay for focus to settle."""
        text = getattr(self, "_tray_pending_inject", None)
        self._tray_pending_inject = None
        if not text:
            return

        inject_text(text)
        logger.info("Tray injected: %r", text[:50])
        if self._menubar is not None:
            self._menubar.set_status_text("Pasted!")

    def _tray_send_current(self) -> None:
        """Send the current tray entry to the assistant and consume it."""
        if not self._tray_stack:
            # Nothing to send — make sure tray state is clean
            if self._tray_active:
                self._dismiss_tray()
            return
        if not self._tray_active:
            return
        entry = self._get_tray_entry(self._tray_index)
        if not self._tray_entry_allows_text_action(entry):
            self._deny_read_only_stack_action()
            return
        text = entry.text

        # Remove consumed entry from stack
        self._remove_surface_for_tray_entry(entry)
        del self._tray_stack[self._tray_index]
        if self._tray_index >= len(self._tray_stack) and self._tray_stack:
            self._tray_index = len(self._tray_stack) - 1

        self._tray_active = False
        self._detector.tray_active = False
        if self._glow is not None:
            self._glow.hide()
        self._cancel_recovery()

        if self._command_client is not None:
            self._send_text_as_command(text)
        else:
            logger.warning("Tray send — no command client configured")
            if self._menubar is not None:
                self._menubar.set_status_text("Ready — hold spacebar")

    def _add_assistant_content_to_tray(self, text: str) -> dict:
        """Place assistant-created content into the tray on the main thread.

        Must be called from a background thread — uses waitUntilDone=True to
        synchronously dispatch tray mutation onto the main thread. Relies on
        tool calls being executed sequentially (the command.py tool loop) so
        that _tray_tool_result is never written concurrently.
        """
        self._tray_tool_result = None
        self.performSelectorOnMainThread_withObject_waitUntilDone_(
            "toolAddToTray:",
            {"text": text},
            True,
        )
        return self._tray_tool_result or {"error": "Tray update failed"}

    def toolAddToTray_(self, payload: dict) -> None:
        """Main-thread tray mutation entrypoint for command tool calls."""
        text = payload.get("text", "")
        reveal_now = bool(self._tray_active)
        self._add_tray_entry(
            text,
            owner="assistant",
            activate=reveal_now,
        )
        self._tray_tool_result = {
            "status": "added",
            "tray_visible": reveal_now,
            "stack_size": len(self._tray_stack),
            "owner": "assistant",
        }

    # ── command pathway ────────────────────────────────────

    def _send_text_as_command(self, text: str) -> None:
        """Send pre-transcribed text to the command pathway.

        Used when shift+space is pressed during recovery — the text is
        already transcribed, so we skip the audio transcription step and
        go straight to OMLX streaming.
        """
        self._transcription_token += 1
        token = self._transcription_token
        self._transcribing = True
        self._command_tool_used_tts = False
        self._transcribe_start = time.monotonic()

        if self._menubar is not None:
            self._menubar.set_status_text("Sending to assistant…")

        # Dispatch utterance to the main thread for overlay setup
        self.performSelectorOnMainThread_withObject_waitUntilDone_(
            "commandUtteranceReady:",
            {"token": token, "utterance": text},
            False,
        )

        # Stream the command in a background thread
        def _stream():
            self._command_client.set_spoke_headers(
                pathway="command", utterance_id=str(token),
            )
            full_response = ""
            stale_break = False
            try:
                for event in self._command_client.stream_command_events(
                    text,
                    tools=self._tool_schemas,
                    tool_executor=self._make_tool_executor(),
                    cancel_check=lambda: token != self._transcription_token,
                ):
                    if token != self._transcription_token:
                        stale_break = True
                        break  # stale
                    if event.kind == "assistant_delta":
                        full_response += event.text
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "commandToken:", {"token": token, "text": event.text}, False
                        )
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "commandToolEnd:", {"token": token}, False
                        )
                    elif event.kind == "tool_call":
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "commandToken:", {"token": token, "text": event.text}, False
                        )
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "commandToolStart:", {"token": token}, False
                        )
                    elif event.kind == "assistant_final":
                        if not full_response:
                            full_response = event.text
                    elif event.kind == "approval_request":
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "commandApprovalRequired:",
                            {
                                "token": token,
                                "approval_request": event.approval_request,
                            },
                            False,
                        )
                        return
            except urllib.error.HTTPError as exc:
                logger.exception("Command stream failed with HTTP error")
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "commandFailed:",
                    {"token": token, "error": _format_command_http_error(exc)},
                    False,
                )
                return
            except Exception:
                logger.exception("Command stream failed")
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "commandFailed:", {"token": token, "error": "Command failed"}, False
                )
                return
            finally:
                # Repair history only when a stale token break interrupts the
                # streaming loop before the command client can finalize the turn.
                if stale_break and full_response:
                    self._command_client.append_history_pair(text, full_response)
                    logger.info(
                        "Command history saved: %d turns",
                        len(self._command_client._history),
                    )

            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "commandComplete:", {"token": token, "response": full_response}, False
            )

        threading.Thread(target=_stream, daemon=True).start()

    def _make_tool_executor(self):
        """Build a tool executor closure with current app state."""
        scene_cache = self._scene_cache
        raw_tts_client = None
        tts_client = None
        # Get last assistant response for last_response refs
        last_response = None
        try:
            history = self._command_client.history if self._command_client else []
            if history:
                _, last_response = history[-1]
        except (TypeError, ValueError):
            pass

        delegate = self

        class _ToolTTSProxy:
            def __init__(self, client):
                self._client = client

            def speak_async(self, text, *args, **kwargs):
                result = self._client.speak_async(text, *args, **kwargs)
                delegate._command_tool_used_tts = True
                return result

            def speak(self, text, *args, **kwargs):
                result = self._client.speak(text, *args, **kwargs)
                delegate._command_tool_used_tts = True
                return result

            def __getattr__(self, name):
                return getattr(self._client, name)

        def _tool_tts_client(tool_name: str):
            nonlocal raw_tts_client, tts_client
            if tool_name != "read_aloud":
                return None
            if tts_client is not None:
                return tts_client
            raw_tts_client = self._ensure_tts_client(allow_default_voice=True)
            if raw_tts_client is None:
                return None
            tts_client = _ToolTTSProxy(raw_tts_client)
            return tts_client

        def _compact_history(arguments):
            return json.dumps(compact_converge_history(self._command_client, arguments))

        def _executor(name, arguments, **kwargs):
            return execute_tool(
                name=name,
                arguments=arguments,
                scene_cache=scene_cache,
                last_response=last_response,
                tts_client=_tool_tts_client(name),
                tray_writer=self._add_assistant_content_to_tray,
                subagent_manager=getattr(self, "_subagent_manager", None),
                history_compactor=_compact_history,
                **kwargs,
            )
        return _executor

    def _command_transcribe_worker(self, wav_bytes: bytes, token: int, *, capture_id=None) -> None:
        """Background thread: transcribe then send command to OMLX."""
        inference_epoch = self._current_inference_epoch()
        self._command_tool_used_tts = False
        release_cutover = getattr(self, "_preview_cancelled_on_release", False)
        self._wait_for_preview_finalization(release_cutover=release_cutover)

        # Step 1: Transcribe the audio
        if (getattr(self, "_inference_control", None) is not None
                and token != self._transcription_token):
            return
        history = {}
        try:
            utterance = self._transcribe_with_history(
                wav_bytes,
                capture_id=capture_id,
                release_cutover=release_cutover,
                history_ref=history,
                inference_epoch=inference_epoch,
            )
        except Exception as exc:
            logger.exception("Command transcription failed")
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "commandFailed:",
                {"token": token, "error": str(exc)},
                False,
            )
            return

        if not utterance:
            # No speech with shift held = recall last response
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "_recallLastResponse:", {"token": token}, False
            )
            return

        transcribe_ms = (time.monotonic() - self._transcribe_start) * 1000
        logger.info("Command utterance: %r (%.0fms)", utterance, transcribe_ms)

        # Show the utterance in the input overlay before hiding it
        self.performSelectorOnMainThread_withObject_waitUntilDone_(
            "commandUtteranceReady:",
            {"token": token, "utterance": utterance},
            False,
        )

        # Step 2: Stream the command response
        full_response = ""
        stale_break = False
        narrator_started = False  # tracks thinking narrator state, NOT vamp
        vamp_started = False
        first_event_received = False
        try:
            # Start loading vamp if narrator is available.
            # Note: narrator_started stays False — it tracks the thinking
            # narrator lifecycle, not the vamp. The vamp uses the narrator's
            # on_summary callback independently.
            if self._narrator is not None:
                # Start loading vamp — runs in background while the HTTP
                # request blocks during model loading.  Stops when the
                # first event arrives (model is loaded and generating).
                model_id = getattr(self, "_command_model_id", "") or ""
                self._narrator.start_loading_vamp(
                    utterance=utterance, model_id=model_id
                )
                vamp_started = True
                # Enable color shimmer — vamp lines will appear after
                # the grace period if the model is genuinely loading.
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "narratorShimmer:", {"active": True}, False
                )

            self._command_client.set_spoke_headers(
                pathway="command", utterance_id=str(token),
            )
            for event in self._command_client.stream_command_events(
                utterance,
                tools=self._tool_schemas,
                tool_executor=self._make_tool_executor(),
                cancel_check=lambda: token != self._transcription_token,
            ):
                if token != self._transcription_token:
                    stale_break = True
                    break  # stale

                # Stop loading vamp on first event from the model
                if not first_event_received:
                    first_event_received = True
                    self._record_history_delivery(
                        history,
                        "command_response_started",
                        "Assistant response started; completion is not verified",
                    )
                    if vamp_started and self._narrator is not None:
                        self._narrator.stop_loading_vamp()
                        vamp_started = False
                    # Only hide narrator label if this ISN'T a thinking event —
                    # thinking will use the label for live summaries.
                    if event.kind != "thinking_delta":
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "narratorHide:", {"token": token}, False
                        )

                if event.kind == "thinking_delta":
                    # Feed thinking tokens to the narrator sidecar
                    if self._narrator is not None:
                        if not narrator_started:
                            self._narrator.start()
                            narrator_started = True
                            # Unsuppress and show "Thinking" on main thread
                            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                                "narratorUnsuppressAndShow:", {
                                    "token": token,
                                }, False
                            )
                        self._narrator.feed(event.text)
                elif event.kind == "assistant_delta" or event.kind == "tool_call":
                    # Stop narrator when visible content starts — produce collapsed summary
                    if narrator_started and self._narrator is not None:
                        self._narrator.stop_and_summarize()
                        narrator_started = False
                        # Hide narrator label immediately so it doesn't overlap response
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "narratorHide:", {"token": token}, False
                        )
                    if event.text:
                        full_response += event.text
                    self.performSelectorOnMainThread_withObject_waitUntilDone_(
                        "commandToken:", {"token": token, "text": event.text}, False
                    )
                    if event.kind == "tool_call":
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "commandToolStart:", {"token": token}, False
                        )
                    else:
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "commandToolEnd:", {"token": token}, False
                        )
                elif event.kind == "assistant_final":
                    if not full_response:
                        full_response = event.text
                elif event.kind == "approval_request":
                    self.performSelectorOnMainThread_withObject_waitUntilDone_(
                        "commandApprovalRequired:",
                        {
                            "token": token,
                            "approval_request": event.approval_request,
                        },
                        False,
                    )
                    return
        except urllib.error.HTTPError as exc:
            logger.exception("Command stream failed with HTTP error")
            error = _format_command_http_error(exc)
            self._record_history_delivery(history, "command_failed", error)
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "commandFailed:",
                {"token": token, "error": error},
                False,
            )
            return
        except Exception as exc:
            logger.exception("Command stream failed")
            self._record_history_delivery(
                history, "command_failed", f"{type(exc).__name__}: {exc}",
            )
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "commandFailed:", {"token": token, "error": "Command failed"}, False
            )
            return
        finally:
            # Always stop the narrator and vamp on stream end
            if vamp_started and self._narrator is not None:
                self._narrator.stop_loading_vamp()
            if narrator_started and self._narrator is not None:
                self._narrator.stop()
            # Repair history only when a stale token break interrupts the
            # streaming loop before the command client can finalize the turn.
            if stale_break and full_response:
                self._command_client.append_history_pair(utterance, full_response)
                logger.info(
                    "Command history saved after stale token break: %d turns",
                    len(self._command_client._history),
                )

        self.performSelectorOnMainThread_withObject_waitUntilDone_(
            "commandComplete:", {"token": token, "response": full_response}, False
        )

    def commandUtteranceReady_(self, payload: dict) -> None:
        """Main thread: show transcribed command, prepare output overlay."""
        if payload["token"] != self._transcription_token:
            return
        utterance = payload["utterance"]
        self._last_command_utterance = utterance
        self._last_command_response = ""
        self._command_streaming_text = ""
        self._pending_command_approval_active = False
        self._pending_command_approval_request = None
        self._detector.approval_active = False
        # Hide the input overlay
        if self._overlay is not None:
            self._overlay.hide()
        # Show the command overlay with the utterance as context
        if self._command_overlay is not None:
            self._sync_command_overlay_brightness(immediate=True)
            self._show_command_overlay(initial_utterance=utterance)
            self._detector.command_overlay_active = True
            logger.info("command_overlay_active -> True (command started)")
        self._command_first_token = True
        if self._menubar is not None:
            self._menubar.set_status_text("Thinking…")

    def commandToolStart_(self, payload: dict) -> None:
        """Main thread: tool execution started."""
        if payload["token"] != self._transcription_token:
            return
        if self._command_overlay is not None:
            self._command_overlay.set_tool_active(True)

    def commandToolEnd_(self, payload: dict) -> None:
        """Main thread: tool execution finished."""
        if payload["token"] != self._transcription_token:
            return
        if self._command_overlay is not None:
            self._command_overlay.set_tool_active(False)

    def narratorUnsuppressAndShow_(self, payload: dict) -> None:
        """Main thread: unsuppress narrator and show 'Thinking' indicator."""
        if payload.get("token") != self._transcription_token:
            return
        overlay = self._command_overlay
        if overlay is not None:
            overlay._narrator_suppressed = False
            overlay.set_narrator_summary("Thinking")

    def narratorHide_(self, payload: dict) -> None:
        """Main thread: hide the narrator label immediately."""
        if payload.get("token") != self._transcription_token:
            return
        overlay = self._command_overlay
        if overlay is not None:
            try:
                overlay._hide_narrator()
            except Exception:
                logger.exception("Command overlay failed to hide narrator")

    def narratorShimmer_(self, payload: dict) -> None:
        """Main thread: enable/disable color shimmer on narrator label."""
        overlay = self._command_overlay
        if overlay is not None:
            try:
                overlay.set_narrator_shimmer(payload.get("active", False))
            except Exception:
                logger.exception("Command overlay failed to set narrator shimmer")

    def narratorCollapsed_(self, payload: dict) -> None:
        """Main thread: inject collapsed thinking summary into the overlay."""
        text = payload.get("text", "")
        if not text:
            return
        overlay = self._command_overlay
        if overlay is not None:
            try:
                overlay.set_thinking_collapsed(text)
            except Exception:
                logger.exception("Command overlay failed to set collapsed thinking")

    def narratorSummary_(self, payload: dict) -> None:
        """Main thread: update the overlay with a narrator thinking summary."""
        summary = payload.get("summary", "")
        if not summary:
            return
        overlay = self._command_overlay
        if overlay is not None:
            try:
                overlay.set_narrator_summary(summary)
            except Exception:
                logger.exception("Command overlay failed to set narrator summary")

    def commandToken_(self, payload: dict) -> None:
        """Main thread: append a streamed token to the command overlay."""
        if payload["token"] != self._transcription_token:
            return
        # Always accumulate streaming text so we can restore the overlay
        # if the user dismisses and re-opens mid-generation.
        text = payload["text"]
        if not hasattr(self, "_command_streaming_text"):
            self._command_streaming_text = ""
        self._command_streaming_text += text
        overlay = self._command_overlay
        # First content token: invert the thinking timer and update status
        if getattr(self, "_command_first_token", False):
            self._command_first_token = False
            if overlay is not None:
                try:
                    overlay.invert_thinking_timer()
                except Exception:
                    logger.exception("Command overlay failed to invert thinking timer")
            if self._menubar is not None:
                self._menubar.set_status_text("Responding…")
        if overlay is not None:
            try:
                overlay.append_token(text)
            except Exception:
                logger.exception("Command overlay failed to append streamed token")

    def commandComplete_(self, payload: dict) -> None:
        """Main thread: command response finished streaming."""
        if payload["token"] != self._transcription_token:
            return
        self._transcribing = False
        self._pending_command_approval_active = False
        self._pending_command_approval_request = None
        self._detector.approval_active = False
        # Reset cancel spring if generation finishes while spring is winding
        self._cancel_spring_active = False
        self._detector.cancel_spring_active = False
        if self._command_overlay is not None:
            self._command_overlay.set_cancel_spring(0.0)
        overlay = self._command_overlay
        if overlay is not None:
            overlay.set_tool_active(False)
        response = payload.get("response", "")
        if response:
            self._last_command_response = response
        if overlay is not None and response:
            try:
                # If the streamed visible body already matches the final
                # response, preserve it in place so collapsed thinking and
                # tool/result ordering do not get rebuilt back to the top.
                if getattr(self, "_command_streaming_text", "") != response:
                    overlay.set_response_text(response)
            except Exception:
                logger.exception("Command overlay failed to apply final response text")
        if overlay is not None:
            try:
                overlay.finish()
            except Exception:
                logger.exception("Command overlay finish failed")
        if self._menubar is not None:
            self._menubar.set_status_text("Ready — hold spacebar")
        # TTS autoplay removed — the model has read_aloud as a tool; if it
        # chose not to call it, the response is text-only.  Clean up the
        # tool-used flag so it doesn't leak across commands.
        self._command_tool_used_tts = False
        if self._glow is not None:
            self._glow.hide()
        # Converge: fire per-turn attractor carving in background
        turn_carver = getattr(self, "_turn_carver", None)
        if turn_carver is not None and response:
            utterance = getattr(self, "_last_command_utterance", "")
            turn_carver.on_turn_complete(utterance, response)

    def commandApprovalRequired_(self, payload: dict) -> None:
        """Main thread: present a pending command approval card on the overlay."""
        if payload["token"] != self._transcription_token:
            return
        approval_request = payload.get("approval_request") or {}
        self._transcribing = False
        self._pending_command_approval_active = True
        self._pending_command_approval_request = approval_request
        self._detector.approval_active = True
        self._detector.command_overlay_active = True
        self._cancel_spring_active = False
        self._detector.cancel_spring_active = False
        overlay = self._command_overlay
        if overlay is not None:
            overlay.set_tool_active(False)
            try:
                overlay.set_response_text(self._compose_pending_approval_overlay_body())
            except Exception:
                logger.exception("Command overlay failed to apply approval text")
            try:
                overlay.finish()
            except Exception:
                logger.exception("Command overlay finish failed during approval presentation")
        if self._menubar is not None:
            self._menubar.set_status_text("Approval needed")

    def _approve_pending_command(self) -> None:
        """Resume a paused command turn after the user approved the pending tool call."""
        if (
            not getattr(self, "_pending_command_approval_active", False)
            or self._command_client is None
        ):
            return
        self._transcribing = True
        self._pending_command_approval_active = False
        self._pending_command_approval_request = None
        self._detector.approval_active = False
        token = self._transcription_token
        if self._menubar is not None:
            self._menubar.set_status_text("Running approved command…")
        overlay = self._command_overlay
        if overlay is not None:
            try:
                approved_body = self._compose_pending_approval_overlay_body(approved=True)
                overlay.set_response_text(approved_body)
            except Exception:
                logger.exception("Command overlay failed to collapse approval card")

        def _resume():
            full_response = ""
            try:
                for event in self._command_client.approve_pending_tool_call(
                    tool_executor=self._make_tool_executor(),
                    cancel_check=lambda: token != self._transcription_token,
                ):
                    if token != self._transcription_token:
                        break
                    if event.kind == "assistant_delta":
                        full_response += event.text
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "commandToken:", {"token": token, "text": event.text}, False
                        )
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "commandToolEnd:", {"token": token}, False
                        )
                    elif event.kind == "tool_call":
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "commandToken:", {"token": token, "text": event.text}, False
                        )
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "commandToolStart:", {"token": token}, False
                        )
                    elif event.kind == "assistant_final":
                        if not full_response:
                            full_response = event.text
                    elif event.kind == "approval_request":
                        self.performSelectorOnMainThread_withObject_waitUntilDone_(
                            "commandApprovalRequired:",
                            {
                                "token": token,
                                "approval_request": event.approval_request,
                            },
                            False,
                        )
                        return
            except Exception:
                logger.exception("Approved command resume failed")
                self.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "commandFailed:", {"token": token, "error": "Command failed"}, False
                )
                return

            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "commandComplete:", {"token": token, "response": full_response}, False
            )

        threading.Thread(target=_resume, daemon=True).start()

    def _cancel_pending_command_approval(self, *, dismiss_overlay: bool = True) -> None:
        """Discard the current pending command approval request."""
        self._transcribing = False
        self._pending_command_approval_active = False
        self._pending_command_approval_request = None
        self._detector.approval_active = False
        if self._command_client is not None:
            self._command_client.cancel_pending_tool_call()
        if dismiss_overlay and self._command_overlay is not None:
            self._dismiss_command_overlay()
            self._detector.command_overlay_active = False
        if self._menubar is not None:
            self._menubar.set_status_text("Ready — hold spacebar")

    def _on_tts_amplitude(self, rms: float) -> None:
        """Called from TTS thread — marshal to main thread."""
        from Foundation import NSNumber
        self.performSelectorOnMainThread_withObject_waitUntilDone_(
            "ttsAmplitudeUpdate:", NSNumber.numberWithFloat_(rms), False
        )

    def ttsAmplitudeUpdate_(self, rms_number) -> None:
        """Main thread: forward TTS amplitude to command overlay."""
        rms = float(rms_number)
        if self._command_overlay is not None:
            try:
                self._command_overlay.update_tts_amplitude(rms)
            except Exception:
                logger.exception("Command overlay amplitude update failed")

    def ttsFinished_(self, _) -> None:
        """Main thread: TTS playback ended — restore overlay opacity."""
        if self._command_overlay is not None:
            try:
                self._command_overlay.tts_stop()
            except Exception:
                logger.exception("Command overlay TTS stop failed")

    def ttsError_(self, message) -> None:
        """Main thread: TTS playback failed — show error in menubar."""
        msg = str(message) if message else "TTS playback failed"
        logger.error("TTS autoplay error surfaced: %s", msg)
        if self._menubar is not None:
            # Truncate for menubar but keep it useful
            short = msg if len(msg) <= 80 else msg[:77] + "..."
            self._menubar.set_status_text(f"TTS error: {short}")

    def commandFailed_(self, payload: dict) -> None:
        """Main thread: show error in the command overlay, then fade."""
        if payload["token"] != self._transcription_token:
            return
        self._transcribing = False
        self._pending_command_approval_active = False
        self._pending_command_approval_request = None
        self._detector.approval_active = False
        error = payload.get("error", "Unknown error")
        error_text = (
            "couldn't reach the model — try again in a moment"
            if error in {"Unknown error", "Command failed"}
            else error
        )
        logger.error("Command pathway error: %s", error)
        if self._glow is not None:
            self._glow.hide()
        if self._overlay is not None:
            self._overlay.hide()
        if getattr(self, "_last_command_utterance", ""):
            self._last_command_response = error_text
        # Show the error in the command overlay like a response
        if self._command_overlay is not None:
            if not self._command_overlay._visible:
                self._sync_command_overlay_brightness(immediate=True)
                try:
                    self._show_command_overlay()
                except Exception:
                    logger.exception("Command overlay show failed during error presentation")
            try:
                self._command_overlay.append_token(error_text)
            except Exception:
                logger.exception("Command overlay append failed during error presentation")
            try:
                self._command_overlay.finish()
                self._detector.command_overlay_active = True
                logger.info("command_overlay_active -> True (command failed)")
            except Exception:
                logger.exception("Command overlay finish failed during error presentation")
        if self._menubar is not None:
            self._menubar.set_status_text("Ready — hold spacebar")

    # ── helpers ─────────────────────────────────────────────

    _MODEL_OPTIONS = [
        ("mlx-community/whisper-tiny.en-mlx", "Tiny.en (float16)"),
        ("mlx-community/whisper-base.en-mlx", "Base.en (float16)"),
        ("mlx-community/whisper-base.en-mlx-8bit", "Base.en (8bit)"),
        ("mlx-community/whisper-small.en-mlx", "Small.en (float16)"),
        ("mlx-community/whisper-small.en-mlx-8bit", "Small.en (8bit)"),
        ("mlx-community/whisper-medium.en-mlx-4bit", "Medium.en (4bit)"),
        ("mlx-community/whisper-medium.en-mlx-8bit", "Medium.en (8bit)"),
        ("mlx-community/whisper-medium.en-mlx", "Medium.en (float16)"),
        ("mlx-community/whisper-large-v3-turbo-4bit", "v3 Large Turbo (4bit)"),
        ("mlx-community/whisper-large-v3-turbo-8bit", "v3 Large Turbo (8bit)"),
        ("mlx-community/whisper-large-v3-turbo", "v3 Large Turbo (float16)"),
        (_WHISPER_CPP_COREML_MODEL_ID, "whisper.cpp CoreML/ANE (configured)"),
        (_NEMOTRON_CPU_MODEL_ID, "Nemotron 3.5 ASR 0.6B (CPU, final only)"),
        (COHERE2_MODEL, "Cohere Transcribe 2 (Local, verbatim)"),
        ("Qwen/Qwen3-ASR-0.6B", "Qwen3 ASR 0.6B (streaming)"),
        (_PARAKEET_MODEL_ID, "Parakeet CTC-110M (CoreML/ANE, preview only)"),
    ]

    # Parakeet is preview-only: too rough for final transcription
    _PREVIEW_ONLY_MODELS = frozenset({_PARAKEET_MODEL_ID})
    _FINAL_ONLY_MODELS = frozenset({_NEMOTRON_CPU_MODEL_ID, COHERE2_MODEL})

    def _select_model(self, model_id):
        """Model picker. Pass None to get the menu list, or a model ID to switch."""
        if model_id is None:
            # Return (model_id, label, enabled) tuples — hide disallowed models
            return [
                (mid, label, True)
                for mid, label in self._MODEL_OPTIONS
                if self._model_allowed(mid)
            ]
        current_preview = getattr(
            self,
            "_preview_model_id",
            os.environ.get("SPOKE_PREVIEW_MODEL")
            or os.environ.get("SPOKE_WHISPER_MODEL")
            or _DEFAULT_PREVIEW_MODEL,
        )
        current_transcription = getattr(
            self,
            "_transcription_model_id",
            os.environ.get("SPOKE_TRANSCRIPTION_MODEL")
            or os.environ.get("SPOKE_WHISPER_MODEL")
            or self._default_transcription_model(),
        )
        current_preview, current_transcription = self._sanitize_model_ids(
            current_preview,
            current_transcription,
        )
        self._apply_model_selection(
            preview_model=current_preview if model_id is None else model_id,
            transcription_model=current_transcription if model_id is None else model_id,
        )

    def _handle_model_menu_action(self, selection):
        """Menu callback for preview/transcription role-specific model choices."""
        if selection is None:
            current_preview = getattr(
                self, "_preview_model_id", _DEFAULT_PREVIEW_MODEL
            )
            current_transcription = getattr(
                self, "_transcription_model_id", self._default_transcription_model()
            )
            current_preview, current_transcription = self._sanitize_model_ids(
                current_preview,
                current_transcription,
            )
            models = self._select_model(None)
            state = {
                "transcription": {
                    "selected": current_transcription,
                    "models": models,
                },
                "preview": {
                    "selected": current_preview,
                    "models": [m for m in models if m[0] not in self._FINAL_ONLY_MODELS],
                },
            }
            launch_target = self._launch_target_menu_state()
            if launch_target is not None:
                state["launch_target"] = launch_target
            if self._command_client is not None:
                assistant_title = "Assistant Model"
                server_unreachable = getattr(self, "_command_server_unreachable", False)
                command_backend = getattr(self, "_command_backend", _DEFAULT_COMMAND_BACKEND)
                cloud_provider = getattr(
                    self,
                    "_command_cloud_provider",
                    self._load_cloud_provider_preference(),
                )
                if server_unreachable:
                    assistant_title = "Assistant Model (server unreachable)"
                state["assistant"] = {
                    "title": assistant_title,
                    "selected": self._command_model_id,
                    "models": (
                        []
                        if server_unreachable
                        else [
                            (model_id, label, selected)
                            for model_id, label, selected in self._command_model_options
                        ]
                    ),
                }
                state["assistant_backend"] = {
                    "title": "Assistant Backend",
                    "items": [
                        (
                            "local",
                            "Local OMLX",
                            getattr(self, "_command_backend", _DEFAULT_COMMAND_BACKEND)
                            == "local",
                            True,
                        ),
                        (
                            "sidecar",
                            "Sidecar OMLX",
                            command_backend == "sidecar",
                            True,
                        ),
                        (
                            "cloud_google",
                            "Google Cloud",
                            command_backend == "cloud" and cloud_provider == "google",
                            True,
                        ),
                        (
                            "cloud_openrouter",
                            "OpenRouter",
                            command_backend == "cloud" and cloud_provider == "openrouter",
                            True,
                        ),
                        ("configure", "Set Sidecar URL…", False, True),
                        ("configure_cloud_google", "Set Google Cloud Endpoint…", False, True),
                        ("configure_cloud_openrouter", "Set OpenRouter Endpoint…", False, True),
                    ],
                }
            tts_client = getattr(self, "_tts_client", None)
            tts_backend = getattr(self, "_tts_backend", "local")
            tts_sidecar_url = getattr(self, "_tts_sidecar_url", "")
            tts_voice_pref = (
                self._load_preference("tts_cloud_voice")
                if tts_backend == "cloud"
                else self._load_preference("tts_voice")
            ) or os.environ.get("SPOKE_TTS_VOICE", "")
            saved_tts_model = (
                self._load_preference("tts_cloud_model")
                if tts_backend == "cloud"
                else self._load_preference("tts_sidecar_model")
                if tts_backend == "sidecar"
                else self._load_preference("tts_model")
            ) or os.environ.get("SPOKE_TTS_MODEL", "")
            if tts_client is not None or tts_voice_pref or saved_tts_model or tts_backend in ("sidecar", "cloud"):
                has_tts_sidecar_url = bool(tts_sidecar_url)
                has_tts_cloud = bool(
                    os.environ.get("GEMINI_API_KEY")
                    or self._load_preference("tts_cloud_api_key")
                    or self._load_preference("command_cloud_api_key")
                )
                tts_backend_labels = {"local": "Local", "sidecar": "Sidecar", "cloud": "Cloud (Gemini)"}
                tts_target = "not active"
                if tts_client is not None:
                    if isinstance(tts_client, CloudTTSClient):
                        tts_target = "Gemini"
                    elif isinstance(tts_client, RemoteTTSClient):
                        tts_target = _url_host(getattr(tts_client, "_base_url", ""))
                    else:
                        tts_target = "local runtime"
                state["tts_backend"] = {
                    "title": f"TTS Backend: {tts_backend_labels.get(tts_backend, tts_backend)}",
                    "items": [
                        ("local", "Local runtime", tts_backend == "local"),
                        ("sidecar", (
                            f"Sidecar ({_url_host(tts_sidecar_url)})"
                            if has_tts_sidecar_url
                            else "Sidecar (not configured)"
                        ), tts_backend == "sidecar", has_tts_sidecar_url),
                        ("cloud", (
                            "Cloud (Gemini)"
                            if has_tts_cloud
                            else "Cloud (no API key)"
                        ), tts_backend == "cloud", has_tts_cloud),
                        ("configure_tts", "Set TTS Sidecar URL\u2026", False, True),
                    ],
                }
                state["tts_endpoint"] = {
                    "title": f"TTS Endpoint: {tts_target}",
                    "note": (
                        "Routing source: Gemini cloud API"
                        if tts_backend == "cloud"
                        else "Routing source: saved sidecar URL"
                        if tts_backend == "sidecar" and has_tts_sidecar_url
                        else "Routing source: local runtime"
                    ),
                }
            whisper_backend = getattr(self, "_whisper_backend", "local")
            preview_backend = getattr(self, "_preview_backend", "local")
            whisper_sidecar_url = getattr(self, "_whisper_sidecar_url", "")
            has_whisper_sidecar_url = bool(whisper_sidecar_url)
            whisper_cloud_url = getattr(self, "_whisper_cloud_url", "")
            has_whisper_cloud = bool(
                whisper_cloud_url and getattr(self, "_whisper_cloud_api_key", "")
            )
            backend_labels = {
                "local": "Local",
                "sidecar": "Sidecar",
                "cloud": "Cloud (OpenAI)",
            }

            def _backend_items(selected: str, local_label="Local Whisper") -> list:
                return [
                    ("local", local_label, selected == "local"),
                    ("sidecar", (
                        f"Sidecar ({_url_host(whisper_sidecar_url)})"
                        if has_whisper_sidecar_url
                        else "Sidecar (not configured)"
                    ), selected == "sidecar", has_whisper_sidecar_url),
                    ("cloud", (
                        "Cloud (OpenAI)"
                        if has_whisper_cloud
                        else "Cloud (not configured)"
                    ), selected == "cloud", has_whisper_cloud),
                    ("configure_whisper", "Set Whisper Sidecar URL\u2026", False, True),
                    ("configure_whisper_cloud", "Set Cloud API Key\u2026", False, True),
                ]

            state["transcription_backend"] = {
                "title": f"Final: {backend_labels.get(whisper_backend, whisper_backend)}",
                "items": _backend_items(whisper_backend, "Local (Cohere 2)"
                                        if current_transcription == COHERE2_MODEL else "Local Whisper"),
            }
            state["preview_backend"] = {
                "title": f"Preview: {backend_labels.get(preview_backend, preview_backend)}",
                "items": _backend_items(preview_backend),
            }
            if self._local_whisper_controls_available():
                eager_eval_available = self._local_whisper_eager_eval_available()
                state["local_whisper"] = {
                    "title": "Local Whisper",
                    "items": [
                        (
                            "decode_timeout",
                            "Decode timeout guard (30s)",
                            getattr(
                                self,
                                "_local_whisper_decode_timeout",
                                _DEFAULT_LOCAL_WHISPER_DECODE_TIMEOUT,
                            )
                            is not None,
                            True,
                        ),
                        (
                            "eager_eval",
                            (
                                "Stability mode (eager eval)"
                                if eager_eval_available
                                else "Stability mode (eager eval) [mlx-whisper update needed]"
                            ),
                            (
                                getattr(
                                    self,
                                    "_local_whisper_eager_eval",
                                    _DEFAULT_LOCAL_WHISPER_EAGER_EVAL,
                                )
                                if eager_eval_available
                                else False
                            ),
                            eager_eval_available,
                        ),
                    ],
                }
            tts = getattr(self, "_tts_client", None)
            show_tts_menus = (
                tts is not None
                or tts_backend in ("sidecar", "cloud")
                or bool(tts_voice_pref)
                or bool(saved_tts_model)
            )
            if show_tts_menus:
                current_tts_model = getattr(tts, "_model_id", "") if tts else saved_tts_model
                if tts_backend == "cloud":
                    cloud_model = self._load_preference("tts_cloud_model") or "gemini-2.5-flash-preview-tts"
                    current_tts_model = current_tts_model or cloud_model
                    tts_models = [(cloud_model, f"Gemini ({cloud_model})", True)]
                elif tts_backend == "sidecar":
                    sidecar_models = self._discover_tts_sidecar_models()
                    if sidecar_models:
                        tts_models = sidecar_models
                    elif current_tts_model:
                        tts_models = [(current_tts_model, f"{current_tts_model} (fallback)", True)]
                    else:
                        tts_models = []
                else:
                    tts_models = [
                        (model_id, label, model_id == current_tts_model)
                        for model_id, label in _TTS_MODELS
                    ]
                tts_unreachable = getattr(self, "_tts_server_unreachable", False)
                if tts_models or (tts_backend == "sidecar" and tts_unreachable):
                    tts_title = "TTS Model"
                    if tts_backend == "sidecar" and tts_unreachable:
                        tts_title = "TTS Model (server unreachable)"
                    state["tts"] = {
                        "title": tts_title,
                        "selected": current_tts_model,
                        "models": tts_models,
                    }
                current_voice = getattr(tts, "_voice", "") if tts else tts_voice_pref
                # Cloud voices come from the preset list
                if tts_backend == "cloud":
                    sidecar_voices = []
                    local_choices = _voice_choices_for_model(current_tts_model, current_voice)
                    # Fall back: if model key didn't match, use Gemini voices directly
                    if local_choices is None:
                        local_choices = [
                            (v, label, v == current_voice) for v, label in GEMINI_VOICES
                        ]
                # Try sidecar discovery first, then local presets
                elif tts_backend == "sidecar":
                    sidecar_voices = self._discover_tts_sidecar_voices(current_tts_model)
                    local_choices = (
                        _voice_choices_for_model(current_tts_model, current_voice)
                        if not sidecar_voices
                        else None
                    )
                else:
                    sidecar_voices = []
                    local_choices = (
                        _voice_choices_for_model(current_tts_model, current_voice)
                        if not sidecar_voices
                        else None
                    )
                if sidecar_voices:
                    voice_models = [
                        (v, v, v == current_voice) for v in sidecar_voices
                    ]
                    state["tts_voice"] = {
                        "type": "choice",
                        "selected": current_voice,
                        "models": voice_models,
                    }
                elif local_choices is not None:
                    voice_label = _voice_preset_label(current_tts_model, current_voice)
                    state["tts_voice"] = {
                        "type": "choice",
                        "title": f"TTS Voice: {voice_label}",
                        "selected": current_voice,
                        "models": local_choices,
                    }
                else:
                    title = f"TTS Voice: {current_voice or '(not set)'}"
                    items = [
                        ("configure_voice", "Set TTS Voice\u2026", False, True),
                    ]
                    if tts_backend == "sidecar":
                        title += " [sidecar /v1/voices needed]"
                        items = [
                            (
                                "voice_discovery_unavailable",
                                "Voice discovery unavailable on this sidecar",
                                False,
                                False,
                            ),
                            *items,
                        ]
                    state["tts_voice"] = {
                        "type": "toggle",
                        "title": title,
                        "items": (
                            items
                        ),
                    }
            return state
        if not isinstance(selection, tuple) or len(selection) != 2:
            self._select_model(selection)
            return
        role, model_id = selection
        if role == "assistant":
            self._apply_command_model_selection(model_id)
            return
        if role == "assistant_backend":
            self._apply_command_backend_selection(model_id)
            return
        if role == "launch_target":
            self._apply_launch_target_selection(model_id)
            return
        if role == "tts_backend":
            self._apply_tts_backend_selection(model_id)
            return
        if role == "tts_voice":
            self._apply_tts_voice_selection(model_id)
            return
        if role == "tts":
            self._apply_tts_model_selection(model_id)
            return
        if role == "transcription_backend":
            self._apply_transcription_backend_selection(model_id)
            return
        if role == "preview_backend":
            self._apply_preview_backend_selection(model_id)
            return
        if role == "local_whisper":
            self._toggle_local_whisper_setting(model_id)
            return
        if role not in {"preview", "transcription"}:
            return
        if role == "transcription" and model_id == COHERE2_MODEL:
            # Older builds send unknown transcription_model IDs to Whisper.
            # Keep their saved backend and model intact during the trial.
            if self._transcription_model_id == model_id or not self._model_allowed(model_id):
                return
            if not self._save_preference("cohere2_final", True):
                if self._menubar is not None:
                    self._menubar.set_status_text("Couldn't save model selection")
                return
            os.environ.pop("SPOKE_TRANSCRIPTION_BACKEND", None)
            os.environ["SPOKE_TRANSCRIPTION_MODEL"] = model_id
            self._relaunch()
            return
        current_preview = getattr(
            self,
            "_preview_model_id",
            os.environ.get("SPOKE_PREVIEW_MODEL")
            or os.environ.get("SPOKE_WHISPER_MODEL")
            or _DEFAULT_PREVIEW_MODEL,
        )
        current_transcription = getattr(
            self,
            "_transcription_model_id",
            os.environ.get("SPOKE_TRANSCRIPTION_MODEL")
            or os.environ.get("SPOKE_WHISPER_MODEL")
            or self._default_transcription_model(),
        )
        current_preview, current_transcription = self._sanitize_model_ids(
            current_preview,
            current_transcription,
        )
        preview_model = current_preview
        transcription_model = current_transcription
        if role == "preview":
            preview_model = model_id
        else:
            transcription_model = model_id
        self._apply_model_selection(preview_model, transcription_model)

    def _current_checkout_root(self) -> Path:
        return Path(__file__).resolve().parents[1]

    def _launch_target_menu_state(self) -> dict | None:
        targets = iter_launch_targets()
        if not targets:
            return None
        current_target = current_launch_target_id(self._current_checkout_root())
        return {
            "title": "Launch Target",
            "selected": current_target,
            "items": [
                (target["id"], target["label"], target["enabled"]) for target in targets
            ],
        }

    def _persist_launch_target_selection(self, target_id: str) -> bool:
        return save_selected_launch_target(target_id)

    def _invoke_launch_target_helper(self, target_id: str) -> bool:
        helper_path = Path(__file__).resolve().parents[1] / "scripts" / "launch-target.sh"
        if not helper_path.is_file():
            logger.warning("Launch target helper is missing: %s", helper_path)
            return False
        import subprocess

        result = subprocess.run(
            ["/bin/bash", str(helper_path), target_id],
            cwd=helper_path.parent.parent,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return result.returncode == 0

    def _apply_launch_target_selection(self, target_id: str) -> None:
        current_target = current_launch_target_id(self._current_checkout_root())
        if not self._persist_launch_target_selection(target_id):
            logger.warning(
                "Skipping launch-target switch because %s could not be persisted",
                target_id,
            )
            if self._menubar is not None:
                self._menubar.set_status_text("Couldn't save launch target")
            return
        if target_id == current_target:
            return
        logger.info("Switching launch target (handoff): %s -> %s", current_target, target_id)
        if not self._invoke_launch_target_helper(target_id):
            if self._menubar is not None:
                self._menubar.set_status_text("Couldn't switch launch target")
            return
        if self._menubar is not None:
            self._menubar.set_status_text(f"Switching to {target_id}…")

    def _apply_model_selection(self, preview_model: str, transcription_model: str) -> None:
        preview_model, transcription_model = self._sanitize_model_ids(
            preview_model,
            transcription_model,
        )
        if not self._model_allowed(preview_model):
            logger.warning(
                "Preview model %s not available on this machine (%.0fGB RAM)",
                preview_model,
                _RAM_GB,
            )
            return
        if not self._model_allowed(transcription_model):
            logger.warning(
                "Transcription model %s not available on this machine (%.0fGB RAM)",
                transcription_model,
                _RAM_GB,
            )
            return
        current_preview = getattr(
            self,
            "_preview_model_id",
            os.environ.get("SPOKE_PREVIEW_MODEL")
            or os.environ.get("SPOKE_WHISPER_MODEL")
            or _DEFAULT_PREVIEW_MODEL,
        )
        current_transcription = getattr(
            self,
            "_transcription_model_id",
            os.environ.get("SPOKE_TRANSCRIPTION_MODEL")
            or os.environ.get("SPOKE_WHISPER_MODEL")
            or self._default_transcription_model(),
        )
        if (
            preview_model == current_preview
            and transcription_model == current_transcription
        ):
            prefs = self._load_model_preferences()
            if (
                prefs.get("preview_model") != preview_model
                or prefs.get("transcription_model") != transcription_model
            ):
                logger.info(
                    "Repairing stale model preferences without relaunch: preview=%s, transcription=%s",
                    preview_model,
                    transcription_model,
                )
                self._save_model_preferences(preview_model, transcription_model)
            return
        logger.info(
            "Switching models (relaunching): preview %s → %s, transcription %s → %s",
            current_preview,
            preview_model,
            current_transcription,
            transcription_model,
        )
        if not self._save_model_preferences(preview_model, transcription_model):
            logger.warning(
                "Skipping relaunch because the new model selection could not be persisted"
            )
            if self._menubar is not None:
                self._menubar.set_status_text("Couldn't save model selection")
            return
        os.environ["SPOKE_PREVIEW_MODEL"] = preview_model
        os.environ["SPOKE_TRANSCRIPTION_MODEL"] = transcription_model
        if preview_model == transcription_model:
            os.environ["SPOKE_WHISPER_MODEL"] = preview_model
        else:
            os.environ.pop("SPOKE_WHISPER_MODEL", None)
        self._relaunch()

    def _default_transcription_model(self) -> str:
        if self._model_allowed(_DEFAULT_TRANSCRIPTION_MODEL):
            return _DEFAULT_TRANSCRIPTION_MODEL
        return _DEFAULT_PREVIEW_MODEL

    def _fallback_model_for_role(self, role: str) -> str:
        if role == "preview":
            return _DEFAULT_PREVIEW_MODEL
        return self._default_transcription_model()

    def _sanitize_model_id(self, model_id: str, *, role: str) -> str:
        # Preview-only models (e.g. Parakeet) must not be used for transcription
        if role == "transcription" and model_id in self._PREVIEW_ONLY_MODELS:
            fallback = self._default_transcription_model()
            logger.warning(
                "Model %s is preview-only and cannot be used for transcription — falling back to %s",
                model_id,
                fallback,
            )
            return fallback
        if role == "preview" and model_id in self._FINAL_ONLY_MODELS:
            fallback = _DEFAULT_PREVIEW_MODEL
            logger.warning(
                "Model %s is final-only and cannot be used for preview — falling back to %s",
                model_id,
                fallback,
            )
            return fallback
        if self._model_allowed(model_id):
            return model_id
        fallback = self._fallback_model_for_role(role)
        logger.warning(
            "%s model %s not available on this machine (%.0fGB RAM) — falling back to %s",
            role.title(),
            model_id,
            _RAM_GB,
            fallback,
        )
        return fallback

    def _sanitize_model_ids(
        self, preview_model: str, transcription_model: str
    ) -> tuple[str, str]:
        return (
            self._sanitize_model_id(preview_model, role="preview"),
            self._sanitize_model_id(transcription_model, role="transcription"),
        )

    def _resolve_whisper_endpoint(self, backend: str) -> tuple[str, str]:
        """Return (url, api_key) for the given backend choice."""
        if backend == "sidecar" and self._whisper_sidecar_url:
            return (self._whisper_sidecar_url, "")
        if backend == "cloud" and self._whisper_cloud_url:
            return (self._whisper_cloud_url, self._whisper_cloud_api_key)
        return ("", "")

    def _resolve_model_ids(self) -> tuple[str, str]:
        prefs = self._load_model_preferences()
        legacy_model = os.environ.get("SPOKE_WHISPER_MODEL")
        explicit_preview_model = os.environ.get("SPOKE_PREVIEW_MODEL") or legacy_model
        explicit_transcription_model = (
            os.environ.get("SPOKE_TRANSCRIPTION_MODEL") or legacy_model
        )
        explicit_backend = os.environ.get("SPOKE_TRANSCRIPTION_BACKEND", "").strip()
        trial = (prefs.get("cohere2_final") is True and not explicit_transcription_model
                 and explicit_backend in {"", "local"})
        raw_preview_model = (
            explicit_preview_model
            or legacy_model
            or prefs.get("preview_model")
            or _DEFAULT_PREVIEW_MODEL
        )
        raw_transcription_model = (
            explicit_transcription_model
            or legacy_model
            or (COHERE2_MODEL if trial else None)
            or prefs.get("transcription_model")
            or self._default_transcription_model()
        )
        if raw_transcription_model == COHERE2_MODEL:
            # A missing trial installation can fall back to local Whisper,
            # but must never send a local request to the saved cloud endpoint.
            if explicit_backend not in {"", "local"}:
                raise ValueError("Cohere 2 requires the local transcription backend")
            self._whisper_backend = "local"
        for role, explicit_model in (
            ("preview", explicit_preview_model),
            ("transcription", explicit_transcription_model),
        ):
            if explicit_model and not self._model_allowed(explicit_model):
                detail = "not available on this machine"
                if explicit_model == _NEMOTRON_CPU_MODEL_ID:
                    detail = NemotronCPUClient.availability_error() or detail
                raise RuntimeError(
                    f"explicit {role} model {explicit_model} is unavailable: {detail}"
                )
        preview_model, transcription_model = self._sanitize_model_ids(
            raw_preview_model,
            raw_transcription_model,
        )
        if (
            # A missing trial runtime is temporary, not a change of saved model.
            not trial
            and not os.environ.get("SPOKE_PREVIEW_MODEL")
            and not os.environ.get("SPOKE_TRANSCRIPTION_MODEL")
            and not legacy_model
            and (
                prefs.get("preview_model") is not None
                or prefs.get("transcription_model") is not None
            )
            and (
                preview_model != raw_preview_model
                or transcription_model != raw_transcription_model
            )
        ):
            logger.info(
                "Repairing unsupported saved model preferences: preview=%s, transcription=%s",
                preview_model,
                transcription_model,
            )
            self._save_model_preferences(preview_model, transcription_model)
        return preview_model, transcription_model

    def _resolve_local_whisper_settings(self) -> tuple[float | None, bool]:
        prefs = self._load_local_whisper_preferences()
        decode_timeout_raw = os.environ.get("SPOKE_LOCAL_WHISPER_DECODE_TIMEOUT")
        if decode_timeout_raw is None and "decode_timeout" in prefs:
            decode_timeout = prefs["decode_timeout"]
        else:
            if decode_timeout_raw is None:
                decode_timeout_raw = _DEFAULT_LOCAL_WHISPER_DECODE_TIMEOUT
            decode_timeout = self._coerce_decode_timeout_setting(decode_timeout_raw)

        eager_eval_raw = os.environ.get("SPOKE_LOCAL_WHISPER_EAGER_EVAL")
        if eager_eval_raw is None:
            if "eager_eval" in prefs:
                eager_eval_raw = prefs["eager_eval"]
            else:
                eager_eval_raw = _DEFAULT_LOCAL_WHISPER_EAGER_EVAL
        eager_eval = self._coerce_eager_eval_setting(eager_eval_raw)
        return decode_timeout, eager_eval

    def _load_local_whisper_preferences(self) -> dict:
        raw_prefs = self._load_preferences()
        prefs = {}
        if "local_whisper_decode_timeout" in raw_prefs:
            prefs["decode_timeout"] = raw_prefs["local_whisper_decode_timeout"]
        if "local_whisper_eager_eval" in raw_prefs:
            prefs["eager_eval"] = raw_prefs["local_whisper_eager_eval"]
        return prefs

    def _preferences_path(self) -> Path:
        override = os.environ.get("SPOKE_MODEL_PREFERENCES_PATH")
        if override:
            return Path(override).expanduser()
        return Path.home() / "Library/Application Support/Spoke/model_preferences.json"

    def _load_preferences(self) -> dict:
        path = self._preferences_path()
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            return {}
        except Exception:
            logger.warning("Failed to read model preferences from %s", path, exc_info=True)
            return {}

    def _load_model_preferences(self) -> dict:
        prefs = self._load_preferences()
        models = {
            "preview_model": prefs.get("preview_model"),
            "transcription_model": prefs.get("transcription_model"),
        }
        if prefs.get("cohere2_final") is True:
            models["cohere2_final"] = True
        return models

    def _load_command_model_preference(self) -> str | None:
        return self._load_preferences().get("command_model")

    def _load_command_backend_preference(self) -> str | None:
        return self._coerce_command_backend(
            self._load_preferences().get("command_backend")
        )

    def _load_command_sidecar_url_preference(self) -> str | None:
        return self._normalize_command_url(
            self._load_preferences().get("command_sidecar_url")
        )

    @staticmethod
    def _coerce_cloud_provider(value: str | None) -> str | None:
        if value is None:
            return None
        provider = str(value).strip().lower()
        if provider in {"google", "openrouter"}:
            return provider
        return None

    def _load_cloud_provider_preference(self) -> str:
        prefs = self._load_preferences()
        provider = self._coerce_cloud_provider(prefs.get("command_cloud_provider"))
        if provider:
            return provider
        legacy_url = self._normalize_command_url(prefs.get("command_cloud_url")) or ""
        if "openrouter.ai" in _url_host(legacy_url).lower():
            return "openrouter"
        return _DEFAULT_CLOUD_PROVIDER

    def _load_cloud_url_preference(self, provider: str | None = None) -> str | None:
        provider = self._coerce_cloud_provider(provider) or self._load_cloud_provider_preference()
        prefs = self._load_preferences()
        if provider == "openrouter":
            legacy_url = self._normalize_command_url(prefs.get("command_cloud_url"))
            if legacy_url and "openrouter.ai" in _url_host(legacy_url).lower():
                return self._normalize_command_url(
                    prefs.get("command_cloud_openrouter_url") or legacy_url
                )
            return self._normalize_command_url(
                prefs.get("command_cloud_openrouter_url")
            )
        return self._normalize_command_url(
            prefs.get("command_cloud_google_url") or prefs.get("command_cloud_url")
        )

    def _load_cloud_api_key_preference(self, provider: str | None = None) -> str | None:
        provider = self._coerce_cloud_provider(provider) or self._load_cloud_provider_preference()
        prefs = self._load_preferences()
        if provider == "openrouter":
            legacy_url = self._normalize_command_url(prefs.get("command_cloud_url")) or ""
            val = (
                prefs.get("command_cloud_openrouter_api_key")
                or (
                    prefs.get("command_cloud_api_key")
                    if "openrouter.ai" in _url_host(legacy_url).lower()
                    else None
                )
            )
        else:
            val = prefs.get("command_cloud_google_api_key") or prefs.get("command_cloud_api_key")
        return str(val).strip() if val else None

    def _load_cloud_model_preference(self, provider: str | None = None) -> str | None:
        provider = self._coerce_cloud_provider(provider) or self._load_cloud_provider_preference()
        prefs = self._load_preferences()
        if provider == "openrouter":
            legacy_url = self._normalize_command_url(prefs.get("command_cloud_url")) or ""
            val = (
                prefs.get("command_cloud_openrouter_model")
                or (
                    prefs.get("command_cloud_model")
                    if "openrouter.ai" in _url_host(legacy_url).lower()
                    else None
                )
            )
        else:
            val = prefs.get("command_cloud_google_model") or prefs.get("command_cloud_model")
        return str(val).strip() if val else None

    def _save_command_cloud_provider_preference(self, provider: str) -> bool:
        provider = self._coerce_cloud_provider(provider)
        if provider is None:
            return False
        payload = self._load_preferences()
        payload["command_cloud_provider"] = provider
        return self._save_preferences(payload)

    def _save_cloud_preferences(
        self, provider: str, cloud_url: str, cloud_api_key: str, cloud_model: str
    ) -> bool:
        provider = self._coerce_cloud_provider(provider)
        if provider is None:
            return False
        payload = self._load_preferences()
        normalized_url = self._normalize_command_url(cloud_url)
        normalized_key = cloud_api_key.strip() if cloud_api_key else ""
        normalized_model = cloud_model.strip() if cloud_model else ""
        payload["command_cloud_provider"] = provider
        if provider == "openrouter":
            payload["command_cloud_openrouter_url"] = normalized_url
            payload["command_cloud_openrouter_api_key"] = normalized_key
            payload["command_cloud_openrouter_model"] = normalized_model
        else:
            payload["command_cloud_google_url"] = normalized_url
            payload["command_cloud_google_api_key"] = normalized_key
            payload["command_cloud_google_model"] = normalized_model
            # Keep legacy generic keys aligned with Google Cloud because
            # adjacent Gemini/TTS plumbing still reads them.
            payload["command_cloud_url"] = normalized_url
            payload["command_cloud_api_key"] = normalized_key
            payload["command_cloud_model"] = normalized_model
        return self._save_preferences(payload)

    def _save_cloud_model_preference(self, provider: str, model_id: str) -> bool:
        provider = self._coerce_cloud_provider(provider)
        if provider is None:
            return False
        payload = self._load_preferences()
        model_id = model_id.strip()
        if provider == "openrouter":
            payload["command_cloud_openrouter_model"] = model_id
        else:
            payload["command_cloud_google_model"] = model_id
            payload["command_cloud_model"] = model_id
        return self._save_preferences(payload)

    def _save_model_preferences(
        self, preview_model: str, transcription_model: str
    ) -> bool:
        payload = self._load_preferences()
        payload["preview_model"] = preview_model
        if transcription_model == COHERE2_MODEL:
            payload["cohere2_final"] = True
        else:
            if payload.pop("cohere2_final", False):
                payload["whisper_backend"] = "local"
            payload["transcription_model"] = transcription_model
        return self._save_preferences(payload)

    def _save_command_model_preference(self, model_id: str) -> bool:
        payload = self._load_preferences()
        payload["command_model"] = model_id
        return self._save_preferences(payload)

    def _save_command_backend_preferences(
        self, backend: str, sidecar_url: str | None
    ) -> bool:
        payload = self._load_preferences()
        payload["command_backend"] = self._coerce_command_backend(backend)
        normalized_sidecar_url = self._normalize_command_url(sidecar_url)
        if normalized_sidecar_url:
            payload["command_sidecar_url"] = normalized_sidecar_url
        else:
            payload.pop("command_sidecar_url", None)
        return self._save_preferences(payload)

    def _save_local_whisper_preferences(
        self, decode_timeout: float | None, eager_eval: bool
    ) -> bool:
        payload = self._load_preferences()
        payload["local_whisper_decode_timeout"] = decode_timeout
        payload["local_whisper_eager_eval"] = eager_eval
        return self._save_preferences(payload)

    def _save_preferences(self, payload: dict) -> bool:
        path = self._preferences_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.rename(path)
            return True
        except Exception:
            logger.warning("Failed to save model preferences to %s", path, exc_info=True)
            return False

    def _load_preference(self, key: str):
        return self._load_preferences().get(key)

    def _save_preference(self, key: str, value) -> bool:
        payload = self._load_preferences()
        if key == "whisper_backend":
            payload.pop("cohere2_final", None)
        payload[key] = value
        return self._save_preferences(payload)

    @staticmethod
    def _coerce_command_backend(value: str | None) -> str | None:
        if value is None:
            return None
        backend = str(value).strip().lower()
        if backend in {"local", "sidecar", "cloud"}:
            return backend
        return None

    @staticmethod
    def _normalize_command_url(value: str | None) -> str | None:
        if value is None:
            return None
        normalized = str(value).strip().rstrip("/")
        return normalized or None

    def _resolve_command_backend(self) -> tuple[str | None, str | None]:
        pref_backend = self._load_command_backend_preference()
        pref_sidecar_url = self._load_command_sidecar_url_preference()

        if pref_backend == "sidecar" and pref_sidecar_url:
            return "sidecar", pref_sidecar_url
        if pref_backend == "sidecar" and not pref_sidecar_url:
            logger.warning(
                "Saved assistant backend is sidecar but no sidecar URL is configured; falling back to local OMLX"
            )
        if pref_backend == "cloud":
            provider = self._load_cloud_provider_preference()
            cloud_url = self._load_cloud_url_preference(provider) or _default_cloud_url_for_provider(provider)
            return "cloud", cloud_url
        return "local", _DEFAULT_COMMAND_URL

    def _resolve_command_cloud_api_key(
        self, cloud_url: str | None, provider: str | None = None
    ) -> str:
        provider = self._coerce_cloud_provider(provider) or self._load_cloud_provider_preference()
        persisted = self._load_cloud_api_key_preference(provider)
        if persisted:
            return persisted
        if provider == "openrouter":
            provider_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
            if provider_key:
                return provider_key
        if provider == "google":
            provider_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if provider_key:
                return provider_key
        host = _url_host(cloud_url or "").lower()
        if "openrouter.ai" in host:
            provider_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
            if provider_key:
                return provider_key
        if "googleapis.com" in host or "generativelanguage.googleapis.com" in host:
            provider_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if provider_key:
                return provider_key
        return os.environ.get("SPOKE_COMMAND_CLOUD_API_KEY", "").strip()

    def _ensure_tts_client(self, *, allow_default_voice: bool = False):
        """Return the active TTS client, building it lazily when appropriate."""
        tts = getattr(self, "_tts_client", None)
        if tts is not None:
            return tts
        tts = self._build_tts_client(allow_default_voice=allow_default_voice)
        if tts is not None:
            self._tts_client = tts
            if isinstance(tts, CloudTTSClient):
                backend_label = "cloud"
            elif isinstance(tts, RemoteTTSClient):
                backend_label = "sidecar"
            else:
                backend_label = "local"
            logger.info("TTS enabled: backend=%s voice=%s", backend_label, getattr(tts, "_voice", ""))
        return tts

    def _build_tts_client(self, *, allow_default_voice: bool = False):
        """Build a TTS client based on backend preference and env vars."""
        voice = self._load_preference("tts_voice") or os.environ.get("SPOKE_TTS_VOICE")
        if self._tts_backend == "cloud":
            api_key = (
                self._load_preference("tts_cloud_api_key")
                or os.environ.get("GEMINI_API_KEY", "")
                or self._load_preference("command_cloud_api_key")
            )
            if not api_key:
                logger.warning("Cannot build cloud TTS client: no API key")
                return None
            cloud_voice = self._load_preference("tts_cloud_voice") or voice or "Aoede"
            cloud_model = (
                self._load_preference("tts_cloud_model")
                or "gemini-2.5-flash-preview-tts"
            )
            return CloudTTSClient(
                api_key=api_key,
                model=cloud_model,
                voice=cloud_voice,
            )
        if self._tts_backend == "sidecar" and self._tts_sidecar_url:
            if not voice:
                return None
            model_id = (
                self._load_preference("tts_sidecar_model")
                or os.environ.get("SPOKE_TTS_MODEL", "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit")
            )
            return RemoteTTSClient(
                base_url=self._tts_sidecar_url,
                model_id=model_id,
                voice=voice,
            )
        model_id = (
            self._load_preference("tts_model")
            or os.environ.get("SPOKE_TTS_MODEL", "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit")
        )
        if not voice and not allow_default_voice:
            return None
        return TTSClient(
            model_id=model_id,
            voice=voice or None,
            gpu_lock=self._local_inference_lock,
        )

    def _discover_tts_sidecar_models(self) -> list[tuple[str, str, bool]]:
        """Fetch available models from the TTS sidecar's /v1/models endpoint."""
        url = getattr(self, "_tts_sidecar_url", "")
        if not url:
            self._tts_server_unreachable = True
            return []
        import urllib.request
        import urllib.error
        models_url = f"{url.rstrip('/')}/v1/models"
        try:
            req = urllib.request.Request(models_url, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
        except Exception:
            logger.warning("Failed to fetch TTS sidecar models from %s", models_url, exc_info=True)
            self._tts_server_unreachable = True
            return []
        self._tts_server_unreachable = False
        current_model = ""
        tts = getattr(self, "_tts_client", None)
        if tts is not None:
            current_model = getattr(tts, "_model_id", "")
        entries = data.get("data", []) if isinstance(data, dict) else []
        options = []
        for entry in entries:
            model_id = entry.get("id", "") if isinstance(entry, dict) else str(entry)
            if model_id:
                options.append((model_id, model_id, model_id == current_model))
        return options

    def _discover_tts_sidecar_voices(self, model_name: str = "") -> list[str]:
        """Fetch available voices from the TTS sidecar's /v1/voices endpoint."""
        url = getattr(self, "_tts_sidecar_url", "")
        if not url:
            return []
        import urllib.request
        import urllib.error
        import urllib.parse
        voices_url = f"{url.rstrip('/')}/v1/voices"
        if model_name:
            voices_url += f"?model_name={urllib.parse.quote(model_name)}"
        try:
            req = urllib.request.Request(voices_url, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
        except Exception:
            logger.warning("Failed to fetch TTS sidecar voices from %s", voices_url, exc_info=True)
            return []
        entries = data.get("data", []) if isinstance(data, dict) else []
        voices: list[str] = []
        for entry in entries:
            if isinstance(entry, dict):
                voices.extend(entry.get("voices", []))
        return voices

    def _apply_tts_backend_selection(self, backend: str) -> None:
        """Switch TTS backend between 'local', 'sidecar', and 'cloud', then relaunch."""
        if backend == "configure_tts":
            self._configure_tts_sidecar_url()
            return
        if backend == self._tts_backend:
            return
        if backend == "sidecar" and not self._tts_sidecar_url:
            logger.warning("Cannot switch to sidecar: no TTS sidecar URL configured")
            if self._menubar is not None:
                self._menubar.set_status_text("No TTS sidecar URL configured")
            return
        if backend == "cloud":
            api_key = (
                self._load_preference("tts_cloud_api_key")
                or os.environ.get("GEMINI_API_KEY", "")
                or self._load_preference("command_cloud_api_key")
            )
            if not api_key:
                logger.warning("Cannot switch to cloud TTS: no GEMINI_API_KEY")
                if self._menubar is not None:
                    self._menubar.set_status_text("No Gemini API key configured")
                return
            # Default to Aoede voice when switching to cloud for the first time.
            # Use a separate preference key so we don't clobber the local/sidecar voice.
            cloud_voice = self._load_preference("tts_cloud_voice")
            if not cloud_voice or not any(v == cloud_voice for v, _ in GEMINI_VOICES):
                self._save_preference("tts_cloud_voice", "Aoede")
        logger.info("Switching TTS backend: %s -> %s", self._tts_backend, backend)
        self._save_preference("tts_backend", backend)
        self._tts_backend = backend
        self._relaunch()

    def _configure_tts_sidecar_url(self) -> None:
        """Show a dialog to set or change the TTS sidecar URL."""
        current_url = getattr(self, "_tts_sidecar_url", "") or _DEFAULT_TTS_SIDECAR_URL
        alert = NSAlert.new()
        alert.setMessageText_("TTS Sidecar URL")
        alert.setInformativeText_(
            "Enter the base URL for the OpenAI-compatible /v1/audio/speech endpoint."
        )
        field = _PastableTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 320, 24))
        field.setStringValue_(current_url)
        alert.setAccessoryView_(field)
        alert.addButtonWithTitle_("Save")
        alert.addButtonWithTitle_("Cancel")
        alert.layout()
        alert.window().makeFirstResponder_(field)
        response = _run_modal_with_paste(alert)
        if response != 1000:
            return
        value = field.stringValue()
        if not isinstance(value, str):
            return
        value = value.strip().rstrip("/")
        if not value:
            return
        self._save_preference("tts_sidecar_url", value)
        self._tts_sidecar_url = value
        logger.info("TTS sidecar URL saved: %s", value)
        if self._tts_backend == "sidecar":
            self._relaunch()
            return
        if self._menubar is not None:
            self._menubar.set_status_text("TTS sidecar URL saved")

    def _apply_transcription_backend_selection(self, backend: str) -> None:
        """Switch Whisper transcription backend between local/sidecar/cloud, then relaunch."""
        if backend == "configure_whisper":
            self._configure_whisper_sidecar_url()
            return
        if backend == "configure_whisper_cloud":
            self._configure_whisper_cloud()
            return
        if backend == getattr(self, "_whisper_backend", "local"):
            return
        if backend == "sidecar" and not getattr(self, "_whisper_sidecar_url", ""):
            logger.warning("Cannot switch to sidecar: no Whisper sidecar URL configured")
            if self._menubar is not None:
                self._menubar.set_status_text("No Whisper sidecar URL configured")
            return
        if backend == "cloud" and not getattr(self, "_whisper_cloud_api_key", ""):
            logger.warning("Cannot switch to cloud: no API key configured")
            if self._menubar is not None:
                self._menubar.set_status_text("No cloud API key configured")
            return
        logger.info("Switching Whisper backend: %s -> %s", self._whisper_backend, backend)
        if not self._save_preference("whisper_backend", backend):
            if self._menubar is not None:
                self._menubar.set_status_text("Couldn't save backend selection")
            return
        self._whisper_backend = backend
        # execv inherits overrides. An explicit menu choice must win on relaunch.
        os.environ.pop("SPOKE_TRANSCRIPTION_BACKEND", None)
        if backend != "local":
            for key in ("SPOKE_TRANSCRIPTION_MODEL", "SPOKE_WHISPER_MODEL"):
                if os.environ.get(key) == COHERE2_MODEL:
                    os.environ.pop(key)
        self._relaunch()

    def _apply_preview_backend_selection(self, backend: str) -> None:
        """Switch preview (partials) backend between local/sidecar/cloud, then relaunch."""
        if backend == "configure_whisper":
            self._configure_whisper_sidecar_url()
            return
        if backend == "configure_whisper_cloud":
            self._configure_whisper_cloud()
            return
        if backend == getattr(self, "_preview_backend", "local"):
            return
        if backend == "sidecar" and not getattr(self, "_whisper_sidecar_url", ""):
            logger.warning("Cannot switch preview to sidecar: no Whisper sidecar URL configured")
            if self._menubar is not None:
                self._menubar.set_status_text("No Whisper sidecar URL configured")
            return
        if backend == "cloud" and not getattr(self, "_whisper_cloud_api_key", ""):
            logger.warning("Cannot switch preview to cloud: no API key configured")
            if self._menubar is not None:
                self._menubar.set_status_text("No cloud API key configured")
            return
        logger.info("Switching preview backend: %s -> %s", self._preview_backend, backend)
        self._save_preference("preview_backend", backend)
        self._preview_backend = backend
        self._relaunch()

    def _configure_whisper_sidecar_url(self) -> None:
        """Show a dialog to set or change the Whisper sidecar URL."""
        current_url = getattr(self, "_whisper_sidecar_url", "") or ""
        alert = NSAlert.new()
        alert.setMessageText_("Whisper Sidecar URL")
        alert.setInformativeText_(
            "Enter the base URL for the OpenAI-compatible "
            "/v1/audio/transcriptions endpoint."
        )
        field = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 320, 24))
        field.setStringValue_(current_url)
        alert.setAccessoryView_(field)
        alert.addButtonWithTitle_("Save")
        alert.addButtonWithTitle_("Cancel")
        response = alert.runModal()
        if response != 1000:
            return
        value = field.stringValue()
        if not isinstance(value, str):
            return
        value = value.strip().rstrip("/")
        if not value:
            return
        self._save_preference("whisper_sidecar_url", value)
        self._whisper_sidecar_url = value
        logger.info("Whisper sidecar URL saved: %s", value)
        if self._whisper_backend == "sidecar":
            self._relaunch()
            return
        if self._menubar is not None:
            self._menubar.set_status_text("Whisper sidecar URL saved")

    def _configure_whisper_cloud(self) -> None:
        """Show a dialog to set or change the OpenAI Whisper cloud API key."""
        current_key = getattr(self, "_whisper_cloud_api_key", "") or ""

        alert = NSAlert.new()
        alert.setMessageText_("Cloud Whisper (OpenAI)")
        alert.setInformativeText_(
            "Enter your OpenAI API key for cloud transcription.\n"
            "Uses the whisper-1 model at api.openai.com."
        )
        field = NSTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 320, 24))
        field.setStringValue_(current_key)
        field.setPlaceholderString_("sk-...")
        alert.setAccessoryView_(field)
        alert.addButtonWithTitle_("Save")
        alert.addButtonWithTitle_("Cancel")
        response = alert.runModal()
        if response != 1000:
            return
        value = field.stringValue()
        if not isinstance(value, str):
            return
        value = value.strip()
        if not value:
            return
        self._save_preference("whisper_cloud_api_key", value)
        self._save_preference("whisper_cloud_url", _DEFAULT_WHISPER_CLOUD_URL)
        self._save_preference("whisper_cloud_model", _DEFAULT_WHISPER_CLOUD_MODEL)
        self._whisper_cloud_api_key = value
        self._whisper_cloud_url = _DEFAULT_WHISPER_CLOUD_URL
        self._whisper_cloud_model = _DEFAULT_WHISPER_CLOUD_MODEL
        logger.info("Whisper cloud API key saved")
        # Auto-switch to cloud if not already on it.
        if self._whisper_backend != "cloud":
            self._apply_transcription_backend_selection("cloud")
            return
        self._relaunch()

    def _get_client(
        self,
        whisper_url: str,
        model_id: str,
        api_key: str = "",
        timeout: float | None = None,
    ):
        remote_timeout = timeout if whisper_url else None
        cache_key = (whisper_url, model_id, api_key, remote_timeout)
        if cache_key in self._client_cache:
            return self._client_cache[cache_key]
        client = self._build_client(
            whisper_url,
            model_id,
            api_key=api_key,
            timeout=timeout,
        )
        self._client_cache[cache_key] = client
        return client

    def _build_client(
        self,
        whisper_url: str,
        model_id: str,
        api_key: str = "",
        timeout: float | None = None,
    ):
        if model_id == COHERE2_MODEL:
            if whisper_url:
                raise ValueError("Cohere 2 requires the local transcription backend")
            return Cohere2Client()
        if whisper_url:
            logger.info("Using remote transcription: %s (%s)", whisper_url, model_id)
            kwargs = {}
            if timeout is not None:
                kwargs["timeout"] = timeout
            return TranscriptionClient(
                base_url=whisper_url,
                model=model_id,
                api_key=api_key,
                isolated=True,
                **kwargs,
            )
        if model_id == _PARAKEET_MODEL_ID:
            model_dir = self._resolve_parakeet_model_dir()
            logger.info("Using Parakeet CoreML: %s", model_dir)
            return ParakeetCoreMLClient(model_dir=model_dir)
        if model_id == _WHISPER_CPP_COREML_MODEL_ID:
            logger.info("Using whisper.cpp CoreML transcription route")
            return WhisperCppCoreMLClient()
        if model_id == _NEMOTRON_CPU_MODEL_ID:
            logger.info("Using Nemotron 3.5 ASR through the explicit CPU route")
            return NemotronCPUClient()
        if model_id.startswith("Qwen/"):
            logger.info("Using local Qwen3 ASR: %s", model_id)
            return LocalQwenClient(model=model_id)
        logger.info("Using local transcription: %s", model_id)
        return LocalTranscriptionClient(
            model=model_id,
            isolated=True,
            decode_timeout=getattr(
                self,
                "_local_whisper_decode_timeout",
                _DEFAULT_LOCAL_WHISPER_DECODE_TIMEOUT,
            ),
            eager_eval=getattr(
                self,
                "_local_whisper_eager_eval",
                _DEFAULT_LOCAL_WHISPER_EAGER_EVAL,
            ),
        )

    def _resolve_parakeet_model_dir(self) -> Path:
        """Return the Parakeet CoreML model directory.

        Checks SPOKE_PARAKEET_MODEL_DIR env var first, then the default HF
        cache location (~/.cache/huggingface/hub/models--FluidInference--parakeet-ctc-110m-coreml/snapshots/).
        Falls back to an empty path so the client can log a clear warning.
        """
        env_dir = os.environ.get("SPOKE_PARAKEET_MODEL_DIR", "")
        if env_dir:
            return Path(env_dir).expanduser()

        # Try HF hub cache — look for the most recent snapshot
        hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
        snapshots = hf_cache / "models--FluidInference--parakeet-ctc-110m-coreml" / "snapshots"
        if snapshots.is_dir():
            candidates = sorted(snapshots.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            for candidate in candidates:
                if (candidate / "AudioEncoder.mlmodelc").exists():
                    return candidate

        # No model found — return a path that will produce a clear warning
        return Path("/nonexistent/parakeet-ctc-110m-coreml")

    def _discover_command_models(
        self, selected_model: str
    ) -> list[tuple[str, str, bool]]:
        command_backend = getattr(self, "_command_backend", "local")
        command_cloud_provider = getattr(
            self,
            "_command_cloud_provider",
            self._load_cloud_provider_preference(),
        )
        server_model_ids: list[str] = []
        server_reachable = True
        if self._command_client is not None:
            try:
                server_model_ids = self._command_client.list_models()
                server_reachable = True
            except Exception:
                server_reachable = False
                logger.warning("Failed to fetch assistant models from OMLX", exc_info=True)
        if command_backend in ("sidecar", "cloud"):
            self._command_server_unreachable = not server_reachable and not server_model_ids
            model_ids = server_model_ids or ([selected_model] if selected_model else [])
        else:
            if not server_reachable:
                # Don't list local-disk models when the server is down —
                # they'll appear selectable but fail on every request.
                logger.info("Local model server unreachable — suppressing disk-only model list")
                model_ids = []
            else:
                local_model_dir = Path(
                    os.environ.get("SPOKE_COMMAND_MODEL_DIR", str(_DEFAULT_COMMAND_MODEL_DIR))
                ).expanduser()
                local_model_ids = _iter_local_command_model_ids(local_model_dir)
                if local_model_ids:
                    local_model_set = set(local_model_ids)
                    model_ids = [
                        model_id
                        for model_id in server_model_ids
                        if model_id in local_model_set
                    ]
                    model_ids.extend(
                        model_id for model_id in local_model_ids if model_id not in model_ids
                    )
                else:
                    model_ids = server_model_ids
        if command_backend == "cloud" and command_cloud_provider == "openrouter":
            model_ids = sorted(model_ids, key=str.casefold)
        seen: set[str] = set()
        options = []
        for model_id in model_ids:
            if not model_id or model_id in seen:
                continue
            seen.add(model_id)
            options.append((model_id, model_id, model_id == selected_model))
        return options

    def _seed_command_model_options(
        self, selected_model: str
    ) -> list[tuple[str, str, bool]]:
        """Seed the Assistant menu — sidecar/cloud queries /v1/models, local uses disk."""
        command_backend = getattr(self, "_command_backend", "local")
        command_cloud_provider = getattr(
            self,
            "_command_cloud_provider",
            self._load_cloud_provider_preference(),
        )
        if command_backend in ("sidecar", "cloud"):
            if self._command_client is not None:
                try:
                    server_model_ids = self._command_client.list_models()
                    if server_model_ids:
                        self._command_server_unreachable = False
                        if command_backend == "cloud" and command_cloud_provider == "openrouter":
                            server_model_ids = sorted(server_model_ids, key=str.casefold)
                        return [
                            (mid, mid, mid == selected_model)
                            for mid in server_model_ids
                        ]
                except Exception:
                    self._command_server_unreachable = True
                    logger.warning(
                        "Model seed failed — falling back to persisted model",
                        exc_info=True,
                    )
            else:
                self._command_server_unreachable = True
            return [(selected_model, selected_model, True)] if selected_model else []
        # Local backend: check server reachability before listing disk models
        server_reachable = False
        server_model_ids: list[str] = []
        if self._command_client is not None:
            try:
                server_model_ids = self._command_client.list_models()
                server_reachable = True
            except Exception:
                logger.info("Local model server unreachable at seed — suppressing model list")
        if not server_reachable:
            return []
        local_model_dir = Path(
            os.environ.get("SPOKE_COMMAND_MODEL_DIR", str(_DEFAULT_COMMAND_MODEL_DIR))
        ).expanduser()
        local_model_ids = _iter_local_command_model_ids(local_model_dir)
        if local_model_ids:
            local_model_set = set(local_model_ids)
            return [
                (model_id, model_id, model_id == selected_model)
                for model_id in [
                    *[
                        model_id
                        for model_id in server_model_ids
                        if model_id in local_model_set
                    ],
                    *[
                        model_id
                        for model_id in local_model_ids
                        if model_id not in server_model_ids
                    ],
                ]
            ]
        return [
            (model_id, model_id, model_id == selected_model)
            for model_id in server_model_ids
        ]

    def _refresh_command_model_options_async(self) -> None:
        if self._command_client is None or self._command_models_refresh_in_flight:
            return
        self._command_models_refresh_in_flight = True

        def _load():
            _record_runtime_phase("command_models.refresh.start")
            options = self._discover_command_models(self._command_model_id)
            _record_runtime_phase(
                "command_models.refresh.succeeded",
                option_count=len(options),
            )
            self.performSelectorOnMainThread_withObject_waitUntilDone_(
                "commandModelsDiscovered:",
                {"options": options},
                False,
            )

        threading.Thread(
            target=_load,
            daemon=True,
            name="command-model-refresh",
        ).start()

    def _sync_turn_carver_model(self, model_id: str | None) -> None:
        """Keep the background Converge carver aligned with the active assistant model."""
        turn_carver = getattr(self, "_turn_carver", None)
        if turn_carver is None or not model_id:
            return
        turn_carver._model = model_id

    def commandModelsDiscovered_(self, payload: dict) -> None:
        command_backend = getattr(self, "_command_backend", "local")
        self._command_models_refresh_in_flight = False
        options = payload.get("options") or []
        self._command_model_options = options
        if command_backend == "local" and options:
            healed_model_id = _reconcile_local_command_model_id(
                current_model=self._command_model_id,
                persisted_model=self._load_command_model_preference(),
                relaunch_model=None,
                env_model=os.environ.get("SPOKE_COMMAND_MODEL"),
                options=options,
            )
            if healed_model_id and healed_model_id != self._command_model_id:
                logger.info(
                    "Healing local assistant model after async discovery: %s -> %s",
                    self._command_model_id,
                    healed_model_id,
                )
                self._command_model_id = healed_model_id
                if self._command_client is not None:
                    self._command_client._model = healed_model_id
                self._sync_turn_carver_model(healed_model_id)
                self._command_model_options = [
                    (model_id, label, model_id == healed_model_id)
                    for model_id, label, _selected in options
                ]
        if (
            command_backend in ("sidecar", "cloud")
            and options
            and self._command_model_id not in {model_id for model_id, _, _ in options}
        ):
            healed_model_id = options[0][0]
            logger.info(
                "Healing stale sidecar assistant model without relaunch: %s -> %s",
                self._command_model_id,
                healed_model_id,
            )
            self._command_model_id = healed_model_id
            if self._command_client is not None:
                self._command_client._model = healed_model_id
            self._sync_turn_carver_model(healed_model_id)
            if not self._save_command_model_preference(healed_model_id):
                logger.warning(
                    "Failed to persist healed sidecar assistant model: %s",
                    healed_model_id,
                )
            if command_backend == "cloud":
                self._save_cloud_model_preference(
                    getattr(self, "_command_cloud_provider", self._load_cloud_provider_preference()),
                    healed_model_id,
                )
            self._command_model_options = [
                (model_id, label, model_id == healed_model_id)
                for model_id, label, _selected in options
            ]
        if self._menubar is not None:
            self._menubar.refresh_menu()

    def _apply_command_model_selection(self, model_id: str) -> None:
        current_model = self._command_model_id
        if model_id == current_model:
            if self._load_command_model_preference() != model_id:
                logger.info(
                    "Repairing stale assistant model preference without relaunch: %s",
                    model_id,
                )
                self._save_command_model_preference(model_id)
            if getattr(self, "_command_backend", None) == "cloud":
                self._save_cloud_model_preference(
                    getattr(self, "_command_cloud_provider", self._load_cloud_provider_preference()),
                    model_id,
                )
            return
        logger.info(
            "Switching assistant model (relaunching): %s -> %s",
            current_model,
            model_id,
        )
        if not self._save_command_model_preference(model_id):
            logger.warning(
                "Skipping relaunch because the assistant model selection could not be persisted"
            )
            if self._menubar is not None:
                self._menubar.set_status_text("Couldn't save model selection")
            return
        if getattr(self, "_command_backend", None) == "cloud":
            self._save_cloud_model_preference(
                getattr(self, "_command_cloud_provider", self._load_cloud_provider_preference()),
                model_id,
            )
        os.environ["SPOKE_RELAUNCH_COMMAND_MODEL"] = model_id
        self._command_model_id = model_id
        self._relaunch()

    def _apply_command_backend_selection(self, selection: str) -> None:
        if selection == "configure":
            self._configure_command_sidecar_url()
            return
        if selection == "configure_cloud_google":
            self._configure_cloud_endpoint("google")
            return
        if selection == "configure_cloud_openrouter":
            self._configure_cloud_endpoint("openrouter")
            return
        target_cloud_provider = None
        if selection == "cloud_google":
            target_cloud_provider = "google"
            selection = "cloud"
        elif selection == "cloud_openrouter":
            target_cloud_provider = "openrouter"
            selection = "cloud"
        if selection not in {"local", "sidecar", "cloud"}:
            return

        current_backend = getattr(self, "_command_backend", _DEFAULT_COMMAND_BACKEND)
        current_cloud_provider = getattr(
            self, "_command_cloud_provider", self._load_cloud_provider_preference()
        )
        current_url = self._normalize_command_url(getattr(self, "_command_url", None))
        current_sidecar_url = self._normalize_command_url(
            getattr(self, "_command_sidecar_url", None)
        )

        target_sidecar_url = current_sidecar_url
        if selection == "sidecar" and target_sidecar_url is None:
            target_sidecar_url = self._prompt_for_command_sidecar_url("")
            if target_sidecar_url is None:
                if self._menubar is not None:
                    self._menubar.set_status_text("Assistant sidecar URL required")
                return

        if selection == "cloud":
            target_cloud_provider = (
                self._coerce_cloud_provider(target_cloud_provider)
                or current_cloud_provider
            )
            cloud_url = (
                self._load_cloud_url_preference(target_cloud_provider)
                or _default_cloud_url_for_provider(target_cloud_provider)
            )
            target_url = cloud_url
        elif selection == "sidecar":
            target_url = target_sidecar_url
        else:
            target_url = _DEFAULT_COMMAND_URL
        persisted_sidecar_url = (
            target_sidecar_url if selection == "sidecar" else current_sidecar_url
        )

        if (
            selection == current_backend
            and target_url == current_url
            and (
                selection != "cloud"
                or target_cloud_provider == current_cloud_provider
            )
        ):
            if (
                self._load_command_backend_preference() != selection
                or self._load_command_sidecar_url_preference() != persisted_sidecar_url
            ):
                self._save_command_backend_preferences(
                    selection, persisted_sidecar_url
                )
            if selection == "cloud":
                self._save_command_cloud_provider_preference(target_cloud_provider)
            return

        logger.info(
            "Switching assistant backend (relaunching): %s -> %s (%s)",
            current_backend,
            selection,
            target_url,
        )
        if not self._save_command_backend_preferences(
            selection, persisted_sidecar_url
        ):
            logger.warning(
                "Skipping relaunch because the assistant backend selection could not be persisted"
            )
            if self._menubar is not None:
                self._menubar.set_status_text("Couldn't save assistant backend")
            return

        if selection == "cloud":
            self._save_command_cloud_provider_preference(target_cloud_provider)

        self._command_backend = selection
        if selection == "cloud":
            self._command_cloud_provider = target_cloud_provider
        self._command_url = target_url
        self._command_sidecar_url = persisted_sidecar_url
        self._relaunch()

    def _configure_command_sidecar_url(self) -> None:
        current_backend = getattr(self, "_command_backend", _DEFAULT_COMMAND_BACKEND)
        current_sidecar_url = self._normalize_command_url(
            getattr(self, "_command_sidecar_url", None)
        )
        sidecar_url = self._prompt_for_command_sidecar_url(current_sidecar_url or "")
        if sidecar_url is None:
            return
        if not self._save_command_backend_preferences(current_backend, sidecar_url):
            logger.warning("Couldn't persist assistant sidecar URL")
            if self._menubar is not None:
                self._menubar.set_status_text("Couldn't save assistant backend")
            return

        self._command_sidecar_url = sidecar_url
        if current_backend == "sidecar":
            self._command_url = sidecar_url
            self._relaunch()
            return
        if self._menubar is not None:
            self._menubar.set_status_text("Assistant sidecar URL saved")

    def _prompt_for_command_sidecar_url(self, current_url: str) -> str | None:
        alert = NSAlert.new()
        alert.setMessageText_("Assistant Sidecar URL")
        alert.setInformativeText_(
            "Enter the OpenAI-compatible base URL for the assistant sidecar."
        )
        field = _PastableTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 320, 24))
        field.setStringValue_(current_url)
        alert.setAccessoryView_(field)
        alert.addButtonWithTitle_("Save")
        alert.addButtonWithTitle_("Cancel")
        alert.layout()
        alert.window().makeFirstResponder_(field)
        response = _run_modal_with_paste(alert)
        if response != 1000:
            return None
        value = field.stringValue()
        if not isinstance(value, str):
            return None
        return self._normalize_command_url(value)

    def _configure_cloud_endpoint(self, provider: str | None = None) -> None:
        provider = self._coerce_cloud_provider(provider) or getattr(
            self, "_command_cloud_provider", self._load_cloud_provider_preference()
        )
        current_url = self._load_cloud_url_preference(provider) or _default_cloud_url_for_provider(provider)
        current_key = self._load_cloud_api_key_preference(provider) or ""
        current_model = self._load_cloud_model_preference(provider) or _default_cloud_model_for_provider(provider)

        alert = NSAlert.new()
        provider_label = _cloud_provider_label(provider)
        alert.setMessageText_(f"{provider_label} Assistant Endpoint")
        if provider == "openrouter":
            alert.setInformativeText_(
                "OpenAI-compatible endpoint for OpenRouter assistant.\n"
                "Example: https://openrouter.ai/api/v1"
            )
        else:
            alert.setInformativeText_(
                "OpenAI-compatible endpoint for Google Cloud assistant.\n"
                "Example: https://generativelanguage.googleapis.com/v1beta/openai"
            )

        from AppKit import NSView
        container = NSView.alloc().initWithFrame_(NSMakeRect(0, 0, 320, 90))

        url_field = _PastableTextField.alloc().initWithFrame_(NSMakeRect(0, 60, 320, 24))
        url_field.setStringValue_(current_url)
        url_field.setPlaceholderString_("Endpoint URL")
        container.addSubview_(url_field)

        key_field = _PastableTextField.alloc().initWithFrame_(NSMakeRect(0, 30, 320, 24))
        key_field.setStringValue_(current_key)
        key_field.setPlaceholderString_("API Key")
        container.addSubview_(key_field)

        model_field = _PastableTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 320, 24))
        model_field.setStringValue_(current_model)
        model_field.setPlaceholderString_(
            "Model (e.g. stepfun/step-3.5-flash:free)"
            if provider == "openrouter"
            else "Model (e.g. gemini-2.5-flash)"
        )
        container.addSubview_(model_field)

        alert.setAccessoryView_(container)
        alert.addButtonWithTitle_("Save")
        alert.addButtonWithTitle_("Cancel")
        alert.layout()
        alert.window().makeFirstResponder_(url_field)
        response = _run_modal_with_paste(alert)
        if response != 1000:
            return

        cloud_url = self._normalize_command_url(
            url_field.stringValue() if isinstance(url_field.stringValue(), str) else ""
        )
        cloud_key = str(key_field.stringValue()).strip() if key_field.stringValue() else ""
        cloud_model = str(model_field.stringValue()).strip() if model_field.stringValue() else ""

        if not cloud_url:
            if self._menubar is not None:
                self._menubar.set_status_text("Cloud endpoint URL required")
            return

        if not self._save_cloud_preferences(provider, cloud_url, cloud_key, cloud_model):
            logger.warning("Couldn't persist cloud endpoint config")
            if self._menubar is not None:
                self._menubar.set_status_text("Couldn't save cloud config")
            return

        self._save_command_cloud_provider_preference(provider)
        if not self._save_command_backend_preferences(
            "cloud", self._normalize_command_url(getattr(self, "_command_sidecar_url", None))
        ):
            logger.warning("Couldn't persist cloud backend selection")
            return

        self._command_backend = "cloud"
        self._command_cloud_provider = provider
        self._command_url = cloud_url
        self._relaunch()

    def _apply_tts_model_selection(self, model_id: str) -> None:
        tts = getattr(self, "_tts_client", None)
        current_model = tts._model_id if tts else None
        if model_id == current_model:
            return
        logger.info(
            "Switching TTS model (relaunching): %s -> %s",
            current_model,
            model_id,
        )
        payload = self._load_preferences()
        tts_backend = getattr(self, "_tts_backend", "local")
        if tts_backend == "cloud":
            payload["tts_cloud_model"] = model_id
        elif tts_backend == "sidecar":
            payload["tts_sidecar_model"] = model_id
        else:
            payload["tts_model"] = model_id
            # Reset voice when switching between incompatible model families
            # (e.g. OmniVoice prompts are not valid Voxtral voice names and
            # vice versa).
            # Reset voice when switching between models with different
            # voice presets (e.g. Voxtral voices ≠ Kokoro voices ≠ OmniVoice
            # prompts).  Set to the first preset of the new model.
            old_presets = _voice_presets_for_model(current_model)
            new_presets = _voice_presets_for_model(model_id)
            if old_presets is not new_presets:
                if new_presets:
                    payload["tts_voice"] = new_presets[0][0]
                else:
                    payload.pop("tts_voice", None)
                logger.info(
                    "Reset tts_voice to %r on model switch (%s -> %s)",
                    payload.get("tts_voice"),
                    current_model,
                    model_id,
                )
        if not self._save_preferences(payload):
            logger.warning(
                "Skipping relaunch because the TTS model selection could not be persisted"
            )
            if self._menubar is not None:
                self._menubar.set_status_text("Couldn't save TTS model selection")
            return
        self._relaunch()

    def _apply_tts_voice_selection(self, selection: str) -> None:
        """Handle TTS voice menu selections."""
        if selection == "configure_voice":
            self._configure_tts_voice()
            return
        # Direct voice name selection from discovered voices
        tts = getattr(self, "_tts_client", None)
        current_voice = getattr(tts, "_voice", "") if tts else ""
        if selection == current_voice:
            return
        # Write to backend-scoped key so cloud voice doesn't clobber local/sidecar
        voice_key = "tts_cloud_voice" if getattr(self, "_tts_backend", "local") == "cloud" else "tts_voice"
        self._save_preference(voice_key, selection)
        logger.info("TTS voice changed: %s -> %s (key=%s)", current_voice, selection, voice_key)
        self._relaunch()

    def _configure_tts_voice(self) -> None:
        """Show a dialog to set the TTS voice name."""
        tts = getattr(self, "_tts_client", None)
        current_voice = getattr(tts, "_voice", "") if tts else ""
        if not current_voice:
            current_voice = self._load_preference("tts_voice") or os.environ.get("SPOKE_TTS_VOICE", "")
        if tts is not None:
            current_model = getattr(tts, "_model_id", "")
        elif getattr(self, "_tts_backend", "local") == "sidecar":
            current_model = (
                self._load_preference("tts_sidecar_model")
                or os.environ.get("SPOKE_TTS_MODEL", "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit")
            )
        else:
            current_model = (
                self._load_preference("tts_model")
                or os.environ.get("SPOKE_TTS_MODEL", "mlx-community/Voxtral-4B-TTS-2603-mlx-4bit")
            )
        is_omnivoice = _is_omnivoice_tts_model(current_model) and getattr(self, "_tts_backend", "local") != "sidecar"
        alert = NSAlert.new()
        alert.setMessageText_("TTS Prompt" if is_omnivoice else "TTS Voice")
        alert.setInformativeText_(
            _omnivoice_prompt_lexicon_text()
            if is_omnivoice
            else "Enter the voice name to use for TTS synthesis."
        )
        field = _PastableTextField.alloc().initWithFrame_(NSMakeRect(0, 0, 320, 24))
        field.setStringValue_(current_voice)
        alert.setAccessoryView_(field)
        alert.addButtonWithTitle_("Save")
        alert.addButtonWithTitle_("Cancel")
        alert.layout()
        alert.window().makeFirstResponder_(field)
        response = _run_modal_with_paste(alert)
        if response != 1000:
            return
        value = field.stringValue()
        if not isinstance(value, str):
            return
        value = value.strip()
        if not value:
            return
        self._save_preference("tts_voice", value)
        logger.info("TTS voice saved: %s", value)
        self._relaunch()

    def _prepare_clients(self) -> None:
        seen_clients = []
        ordered_clients = [
            ("transcription", getattr(self, "_transcription_model_id", None), self._client),
            ("preview", getattr(self, "_preview_model_id", None), self._preview_client),
        ]
        for role, model_id, client in ordered_clients:
            if client is None or any(existing is client for existing in seen_clients):
                continue
            seen_clients.append(client)
            if model_id is not None and not self._model_allowed(model_id):
                raise RuntimeError(
                    f"{role.title()} model {model_id} is not supported on this machine."
                )
            prepare = getattr(client, "prepare", None)
            if callable(prepare):
                with self._local_inference_context(client):
                    prepare()
                _record_runtime_phase(
                    "client.prepare.succeeded",
                    role=role,
                    model=model_id,
                    client_type=type(client).__name__,
                )

    def _close_clients(self) -> None:
        seen_clients = []
        for client in list(getattr(self, "_client_cache", {}).values()) + [
            getattr(self, "_client", None),
            getattr(self, "_preview_client", None),
        ]:
            if client is None or any(existing is client for existing in seen_clients):
                continue
            seen_clients.append(client)
            close = getattr(client, "close", None)
            if callable(close):
                close()

    # ── Heartbeat & model TTL ─────────────────────────────────

    def _register_loaded_models(self) -> None:
        """Tell the heartbeat manager which models are currently resident."""
        hb = getattr(self, "_heartbeat", None)
        if hb is None:
            return
        for client in self._iter_unique_clients():
            loaded = getattr(client, "is_loaded", False)
            if loaded:
                model_id = getattr(client, "_model", None) or getattr(client, "_model_id", None)
                if model_id:
                    hb.register_model(model_id)

    def _start_heartbeat_timer(self) -> None:
        """Schedule the heartbeat timer on the main-thread run loop."""
        from Foundation import NSTimer

        if getattr(self, "_heartbeat_timer", None) is not None:
            return
        hb = getattr(self, "_heartbeat", None)
        if hb is None:
            return
        self._heartbeat_timer = NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            HEARTBEAT_INTERVAL_S,
            self,
            "heartbeatTick:",
            None,
            True,
        )
        # Write the first heartbeat immediately.
        self._heartbeat.tick()
        logger.info(
            "Heartbeat started (interval=%.0fs, model_ttl=%.0fs)",
            HEARTBEAT_INTERVAL_S,
            self._heartbeat._ttl,
        )

    def heartbeatTick_(self, _timer) -> None:
        """NSTimer callback — write heartbeat, evict expired models."""
        # Ensure newly loaded models (e.g. TTS after async warmup) get registered.
        self._register_loaded_models()
        expired = self._heartbeat.tick()
        if expired:
            logger.info("Heartbeat TTL eviction: %s", expired)

    def _evict_model(self, model_id: str) -> None:
        """Eviction callback from HeartbeatManager — unload a model by ID."""
        for client in self._iter_unique_clients():
            client_model = getattr(client, "_model", None) or getattr(client, "_model_id", None)
            if client_model == model_id:
                unload = getattr(client, "unload", None)
                if callable(unload):
                    with self._local_inference_context(client):
                        unload()
                    self._heartbeat.unregister_model(model_id)
                    self._heartbeat.clear_metal_cache()
                    logger.info("Evicted model %s", model_id)
                    return

    def _touch_model(self, client) -> None:
        """Update last-use timestamp for a client's model."""
        hb = getattr(self, "_heartbeat", None)
        if hb is None:
            return
        model_id = getattr(client, "_model", None) or getattr(client, "_model_id", None)
        if model_id:
            hb.touch(model_id)

    def _iter_unique_clients(self):
        """Yield each unique client object (deduplicated)."""
        seen = []
        candidates = list(getattr(self, "_client_cache", {}).values()) + [
            getattr(self, "_client", None),
            getattr(self, "_preview_client", None),
            getattr(self, "_tts_client", None),
        ]
        for client in candidates:
            if client is None or any(c is client for c in seen):
                continue
            seen.append(client)
            yield client

    def _local_whisper_controls_available(self) -> bool:
        if not getattr(self, "_local_mode", False):
            return False
        model_ids = [
            getattr(
                self,
                "_preview_model_id",
                os.environ.get("SPOKE_PREVIEW_MODEL")
                or os.environ.get("SPOKE_WHISPER_MODEL")
                or _DEFAULT_PREVIEW_MODEL,
            ),
            getattr(
                self,
                "_transcription_model_id",
                os.environ.get("SPOKE_TRANSCRIPTION_MODEL")
                or os.environ.get("SPOKE_WHISPER_MODEL")
                or self._default_transcription_model(),
            ),
        ]
        return any(
            model_id
            and not model_id.startswith("Qwen/")
            and model_id not in {COHERE2_MODEL, _PARAKEET_MODEL_ID, _WHISPER_CPP_COREML_MODEL_ID}
            for model_id in model_ids
        )

    def _local_whisper_eager_eval_available(self) -> bool:
        return self._local_whisper_controls_available() and supports_eager_eval()

    def _toggle_local_whisper_setting(self, setting: str) -> None:
        if not self._local_whisper_controls_available():
            return
        if setting == "eager_eval" and not self._local_whisper_eager_eval_available():
            logger.info(
                "Ignoring eager_eval toggle because the installed mlx-whisper build does not support it yet"
            )
            return
        decode_timeout = getattr(
            self,
            "_local_whisper_decode_timeout",
            _DEFAULT_LOCAL_WHISPER_DECODE_TIMEOUT,
        )
        eager_eval = getattr(
            self,
            "_local_whisper_eager_eval",
            _DEFAULT_LOCAL_WHISPER_EAGER_EVAL,
        )
        if setting == "decode_timeout":
            decode_timeout = (
                None
                if decode_timeout is not None
                else _DEFAULT_LOCAL_WHISPER_DECODE_TIMEOUT
            )
        elif setting == "eager_eval":
            eager_eval = not eager_eval
        else:
            return
        self._apply_local_whisper_settings(decode_timeout, eager_eval)

    def _apply_local_whisper_settings(
        self, decode_timeout: float | None, eager_eval: bool
    ) -> None:
        current_timeout = getattr(
            self,
            "_local_whisper_decode_timeout",
            _DEFAULT_LOCAL_WHISPER_DECODE_TIMEOUT,
        )
        current_eager = getattr(
            self,
            "_local_whisper_eager_eval",
            _DEFAULT_LOCAL_WHISPER_EAGER_EVAL,
        )
        if decode_timeout == current_timeout and eager_eval == current_eager:
            return
        logger.info(
            "Switching local Whisper settings (relaunching): decode_timeout %s -> %s, eager_eval %s -> %s",
            current_timeout,
            decode_timeout,
            current_eager,
            eager_eval,
        )
        self._local_whisper_decode_timeout = decode_timeout
        self._local_whisper_eager_eval = eager_eval
        self._save_local_whisper_preferences(decode_timeout, eager_eval)
        self._relaunch()

    @staticmethod
    def _coerce_decode_timeout_setting(value) -> float | None:
        if value is None:
            return _DEFAULT_LOCAL_WHISPER_DECODE_TIMEOUT
        if isinstance(value, (int, float)):
            return None if value <= 0 else float(value)
        normalized = str(value).strip().lower()
        if normalized in {"", "default"}:
            return _DEFAULT_LOCAL_WHISPER_DECODE_TIMEOUT
        if normalized in {"off", "none", "false"}:
            return None
        try:
            timeout = float(normalized)
        except ValueError:
            logger.warning(
                "Invalid SPOKE_LOCAL_WHISPER_DECODE_TIMEOUT=%r; using default %.1fs",
                value,
                _DEFAULT_LOCAL_WHISPER_DECODE_TIMEOUT,
            )
            return _DEFAULT_LOCAL_WHISPER_DECODE_TIMEOUT
        return None if timeout <= 0 else timeout

    @staticmethod
    def _coerce_eager_eval_setting(value) -> bool:
        if value is None:
            return _DEFAULT_LOCAL_WHISPER_EAGER_EVAL
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _format_decode_timeout_env(value: float | None) -> str:
        if value is None:
            return "off"
        value = float(value)
        if value.is_integer():
            return str(int(value))
        return str(value)

    def _relaunch(self) -> None:
        _record_runtime_phase("app.relaunch")
        os.environ["SPOKE_PARENT_LAUNCH_ID"] = _PROCESS_LAUNCH_ID
        os.environ["SPOKE_LAUNCH_ID"] = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._detector.uninstall()
        self._preview_active = False
        self._close_clients()
        self._drain_delivery_receipts()
        os.execv(sys.executable, [sys.executable, "-m", "spoke"])

    def _current_inference_epoch(self):
        control = getattr(self, "_inference_control", None)
        return control.epoch if control is not None else None

    def _local_inference_context(self, client, *, inference_epoch=None):
        lock = getattr(self, "_local_inference_lock", None)
        if lock is None:
            return nullcontext()
        remote = isinstance(client, TranscriptionClient)
        # Touch the model on each local inference so TTL doesn't expire
        # while the model is actively in use.
        if not remote:
            self._touch_model(client)
        from .recording_history import timed_inference_context
        timings = getattr(getattr(self, "_history_trace", None), "inference_timings", None)
        control = getattr(self, "_inference_control", None)
        if control is not None:
            if inference_epoch is None:
                inference_epoch = getattr(getattr(self, "_history_trace", None), "inference_epoch", None)
            return control.context(None if remote else lock, client, epoch=inference_epoch, timings=timings)
        if remote:
            return nullcontext()
        return timed_inference_context(lock, timings)

    def _inject_result_text(
        self,
        text: str,
        status_text: str,
        *,
        switcher_generation: int | None = None,
        delivery_id: str | None = None,
        history: dict | None = None,
    ) -> None:
        if switcher_generation is None:
            switcher_generation = self._diaulos_switcher_presentation_generation()
        records = self._dictation_delivery_records()
        if delivery_id is None:
            delivery_id = f"direct:{uuid.uuid4().hex}"
            records[delivery_id] = PendingDictationDelivery(
                delivery_id=delivery_id,
                text=text,
                switcher_generation=switcher_generation,
                lane="direct",
                token=0,
                status_text=status_text,
                state="ready",
                history=history,
            )
        delivery = records.get(delivery_id)
        if delivery is None:
            logger.warning("Cannot schedule missing dictation delivery %s", delivery_id)
            return
        delivery.status_text = status_text
        self._deliver_dictation(delivery)

    def _deliver_dictation(self, delivery: PendingDictationDelivery) -> None:
        """Request paste without waiting for the non-activating preview to fade."""
        text = delivery.text

        diaulos_switcher = getattr(self, "_diaulos_switcher", None)
        if (
            delivery.switcher_generation
            != self._diaulos_switcher_presentation_generation()
            or self._recording_history_is_key()
            or self._monitor_window_is_key()
            or (
                diaulos_switcher is not None
                and getattr(diaulos_switcher, "visible", False)
                and diaulos_switcher.accepts_dictation()
            )
        ):
            if self._overlay is not None:
                self._overlay.order_out()
            self._add_tray_entry(text, owner="user", activate=False)
            self._record_history_delivery(delivery.history, "saved_to_tray_focus_changed")
            logger.warning(
                "Focus surface changed during insert grace; preserved dictation in tray"
            )
            if self._menubar is not None:
                self._menubar.set_status_text(
                    "Focus changed — dictation saved to tray"
                )
            self._remove_dictation_delivery(delivery.delivery_id)
            self._drain_dictation_deliveries()
            return

        self._add_tray_entry(text, owner="user", activate=False)
        delivery.state = "injecting"
        self._dictation_paste_in_flight = True
        self._refresh_grace_cancel_callback()

        def _on_clipboard_released(state):
            self._record_history_delivery(delivery.history, state)
            current = self._dictation_delivery_records().get(delivery.delivery_id)
            if current is delivery:
                self._remove_dictation_delivery(delivery.delivery_id)
            self._dictation_paste_in_flight = False
            self._drain_dictation_deliveries()

        try:
            self._record_history_delivery(delivery.history, "insert_requested",
                                          "Synthetic paste requested; destination acceptance is unverified")
            if self._menubar is not None:
                self._menubar.set_status_text(delivery.status_text)
            inject_text(
                text,
                on_restored=lambda: _on_clipboard_released("clipboard_restored"),
                on_restore_skipped=lambda: _on_clipboard_released("clipboard_preserved_newer_copy"),
            )
        except Exception as exc:
            self._record_history_delivery(delivery.history, "paste_failed_saved_to_tray",
                                          f"{type(exc).__name__}: {exc}")
            logger.exception(
                "Synthetic paste failed for %s; text remains in tray",
                delivery.delivery_id,
            )
            self._remove_dictation_delivery(delivery.delivery_id)
            self._dictation_paste_in_flight = False
            if self._menubar is not None:
                self._menubar.set_status_text("Paste failed — dictation saved to tray")
            self._drain_dictation_deliveries()
            return
        finally:
            if self._overlay is not None:
                try:
                    self._overlay.hide(fade_duration=self._INSERT_OVERLAY_FADE_OUT_S)
                except Exception:
                    logger.exception("Preview fade failed after paste request")

    def _enter_recovery_mode(self, text: str) -> None:
        """Paste verification failed — enter the tray automatically.

        Recovery mode is tray entered automatically when paste verification
        fails. The tray subsumes recovery as a special case.
        """
        # Save clipboard state for potential restore
        pre = getattr(self, "_pre_paste_clipboard", _NOT_CAPTURED)
        if pre is not _NOT_CAPTURED:
            self._recovery_saved_clipboard = pre
        else:
            self._recovery_saved_clipboard = save_pasteboard()
        self._pre_paste_clipboard = _NOT_CAPTURED

        # Put transcription on pasteboard for manual paste
        set_pasteboard_only(text)

        # Enter tray with the failed paste text
        self._enter_tray(text)

    def _recovery_retry_insert(self) -> None:
        """Spacebar retry: attempt Insert from recovery, OCR verify after.

        Always attempts the paste (just like the normal flow), then uses
        OCR to verify. If it didn't land, bounces the overlay back.
        If it landed, clears recovery state.
        """
        if self._recovery_text is None:
            return

        # No focused element at all → bounce immediately, don't waste time
        if not has_focused_text_input():
            logger.info("Recovery retry — no focused element, bouncing")
            if self._overlay is not None:
                self._overlay.bounce()
            return

        text = self._recovery_text or ""

        # Dismiss overlay so it doesn't appear in the OCR screenshot
        if self._overlay is not None:
            self._overlay.order_out()

        self._recovery_pending_retry_insert = text
        from Foundation import NSTimer
        NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(
            0.05, self, "doRecoveryRetryInsert:", None, False
        )

    def doRecoveryRetryInsert_(self, timer) -> None:
        """Paste recovery retry after a short snapshot-capture window."""
        text = getattr(self, "_recovery_pending_retry_insert", None)
        self._recovery_pending_retry_insert = None
        if text is None:
            return

        inject_text(text)

        if self._menubar is not None:
            self._menubar.set_status_text("Pasted!")
        self._clear_recovery_state()

    def _on_recovery_dismiss(self) -> None:
        """Dismiss button: restore clipboard and hide overlay."""
        if self._recovery_text is None:
            return  # already dismissed
        restore_pasteboard(self._recovery_saved_clipboard)
        if self._overlay is not None:
            self._overlay.dismiss_recovery()
        if self._menubar is not None:
            self._menubar.set_status_text("Ready — hold spacebar")
        self._clear_recovery_state()

    def _on_recovery_insert(self) -> None:
        """Insert button: same as spacebar retry — check first, bounce on failure."""
        self._recovery_retry_insert()

    def doRecoveryInsert_(self, timer) -> None:
        """Delayed paste after recovery Insert — gives target app time to refocus."""
        pending = getattr(self, "_recovery_pending_insert", None)
        if pending is None:
            return
        text, saved = pending
        self._recovery_pending_insert = None

        if not has_focused_text_input():
            # Still no text field — the target app didn't refocus in time.
            # Re-enter recovery mode rather than losing the text.
            logger.warning("Insert failed — target app did not refocus, re-entering recovery")
            self._enter_recovery_mode(text)
            return

        def _on_restored():
            if self._menubar is not None:
                self._menubar.set_status_text("Ready — hold spacebar")

        inject_text(text, on_restored=_on_restored)
        if self._menubar is not None:
            self._menubar.set_status_text("Pasted!")
        self._clear_recovery_state()

    def _on_recovery_clipboard_toggle(self) -> None:
        """Clipboard button: toggle between transcription and original clipboard."""
        if self._recovery_clipboard_state == "idle":
            # First click: transcription is already on clipboard from _enter_recovery_mode
            self._recovery_clipboard_state = "transcription_on_clipboard"
            # Show preview of what was clobbered
            old_text = self._get_clipboard_preview_text(self._recovery_saved_clipboard)
            if self._overlay is not None:
                self._overlay.set_clipboard_preview(old_text)
        elif self._recovery_clipboard_state == "transcription_on_clipboard":
            # Restore old clipboard, show transcription preview
            restore_pasteboard(self._recovery_saved_clipboard)
            self._recovery_clipboard_state = "original_on_clipboard"
            if self._overlay is not None:
                self._overlay.set_clipboard_preview(self._recovery_text or "")
        elif self._recovery_clipboard_state == "original_on_clipboard":
            # Put transcription back on clipboard, show old preview
            set_pasteboard_only(self._recovery_text or "")
            self._recovery_clipboard_state = "transcription_on_clipboard"
            old_text = self._get_clipboard_preview_text(self._recovery_saved_clipboard)
            if self._overlay is not None:
                self._overlay.set_clipboard_preview(old_text)

    def _cancel_recovery(self) -> None:
        """Cancel recovery/tray overlay if active. Restores original clipboard."""
        if getattr(self, "_recovery_text", None) is not None:
            restore_pasteboard(getattr(self, "_recovery_saved_clipboard", None))
            if self._overlay is not None:
                # dismiss_recovery handles button-based recovery mode cleanup.
                # For tray mode (show_tray), we just need to hide the overlay.
                if self._overlay._recovery_mode:
                    self._overlay.dismiss_recovery()
                else:
                    self._overlay.hide()
            self._clear_recovery_state()

    def _clear_recovery_state(self) -> None:
        """Reset recovery state fields."""
        self._recovery_saved_clipboard = None
        self._recovery_text = None
        self._recovery_clipboard_state = "idle"
        self._recovery_pending_insert = None
        self._recovery_pending_retry_insert = None

    @staticmethod
    def _get_clipboard_preview_text(saved: list[tuple[str, bytes]] | None) -> str:
        """Extract a text preview from saved clipboard contents."""
        if not saved:
            return "(empty)"
        for ptype, data in saved:
            if "utf8" in ptype.lower() or "string" in ptype.lower() or "text" in ptype.lower():
                try:
                    return data.decode("utf-8")
                except UnicodeDecodeError:
                    pass
        # Non-text content
        return "(non-text)"

    @staticmethod
    def _model_allowed(model_id: str) -> bool:
        """Guard: some models require specific hardware or installed files."""
        if "large-v3-turbo" in model_id and _RAM_GB < _MIN_RAM_GB_FOR_V3_TURBO:
            return False
        if model_id == _PARAKEET_MODEL_ID:
            # Only show if the model files are present or the user has pointed us at them
            env_dir = os.environ.get("SPOKE_PARAKEET_MODEL_DIR", "")
            if env_dir and (Path(env_dir).expanduser() / "AudioEncoder.mlmodelc").exists():
                return True
            hf_snapshots = (
                Path.home()
                / ".cache"
                / "huggingface"
                / "hub"
                / "models--FluidInference--parakeet-ctc-110m-coreml"
                / "snapshots"
            )
            if hf_snapshots.is_dir():
                return any(
                    (s / "AudioEncoder.mlmodelc").exists() for s in hf_snapshots.iterdir()
                )
            return False
        if model_id == _WHISPER_CPP_COREML_MODEL_ID:
            return WhisperCppCoreMLClient.available()
        if model_id == _NEMOTRON_CPU_MODEL_ID:
            return NemotronCPUClient.available()
        if model_id == COHERE2_MODEL:
            return Cohere2Client.available()
        return True

    def _quit(self) -> None:
        if getattr(self, "_recording_history", None) is not None:
            self._recording_history.cleanup()
        for host in getattr(self, "_monitor_windows", {}).values():
            host.cleanup()
        self._detector.uninstall()
        self._preview_active = False
        hf = getattr(self, "_handsfree", None)
        if hf is not None and hf.is_active:
            hf.disable(reason="app quit")
        if hasattr(self, "_preview_warp_hud") and self._preview_warp_hud is not None:
            self._preview_warp_hud.cleanup()
        if hasattr(self, "_seam_pucker_hud") and self._seam_pucker_hud is not None:
            self._seam_pucker_hud.cleanup()
        if (
            hasattr(self, "_perceptasia_throughglass")
            and self._perceptasia_throughglass is not None
        ):
            self._perceptasia_throughglass.cleanup()
        if self._diaulos_switcher is not None:
            self._diaulos_switcher.cleanup()
        self._close_clients()
        self._drain_delivery_receipts()
        NSApp.terminate_(None)

    def _show_accessibility_alert(self) -> None:
        """Show a dialog explaining the Accessibility permission requirement."""
        alert = NSAlert.new()
        alert.setMessageText_("Accessibility Permission Required")
        alert.setInformativeText_(
            "Spoke needs Accessibility access to detect spacebar holds.\n\n"
            "Go to System Settings → Privacy & Security → Accessibility "
            "and enable access for your terminal app (Terminal, iTerm2, etc.).\n\n"
            "Then relaunch Spoke."
        )
        alert.addButtonWithTitle_("OK")
        # Temporarily become a regular app so the alert is visible
        NSApp.setActivationPolicy_(1)  # NSApplicationActivationPolicyRegular
        alert.runModal()

    def _show_model_load_alert(self, error: Exception) -> None:
        alert = NSAlert.new()
        alert.setMessageText_("Model Load Failed")
        alert.setInformativeText_(
            "Spoke could not prepare the selected models.\n\n"
            f"{error}\n\n"
            "Choose a different model from the menu and Spoke will relaunch."
        )
        alert.addButtonWithTitle_("OK")
        NSApp.setActivationPolicy_(1)
        alert.runModal()


def _acquire_instance_lock() -> None:
    """Single-instance guard — kill any stuck old instance and take the lock."""
    import fcntl
    import errno
    import signal as sig
    import time

    lock_path = _LOCK_PATH
    current_pid = os.getpid()
    parent_pid = os.getppid()
    _record_runtime_phase("instance_lock.start", lock_path=lock_path)
    logger.info(
        "Single-instance guard starting (pid=%d ppid=%d lock=%s)",
        current_pid,
        parent_pid,
        lock_path,
    )
    lock_file = open(lock_path, "a+")
    lock_file.seek(0)
    old_pid: int | None = None
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno not in (None, errno.EAGAIN, errno.EACCES):
            lock_file.close()
            raise
        logger.info(
            "Single-instance guard found an existing lock holder (pid=%d lock=%s)",
            current_pid,
            lock_path,
        )
        try:
            lock_file.seek(0)
            candidate_pid = int(lock_file.read().strip())
            if candidate_pid <= 0 or candidate_pid == current_pid:
                raise ValueError("Invalid predecessor pid")
            old_pid = candidate_pid
            logger.warning(
                "Single-instance guard sending SIGTERM to prior pid=%d from pid=%d",
                old_pid,
                current_pid,
            )
            os.kill(old_pid, sig.SIGTERM)
        except (ValueError, ProcessLookupError, PermissionError):
            pass
        _attempt = 0
        while True:
            time.sleep(0.2)
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (None, errno.EAGAIN, errno.EACCES):
                    lock_file.close()
                    raise
                lock_file.seek(0)
                try:
                    observed_pid = int(lock_file.read().strip())
                except ValueError:
                    observed_pid = None
                if observed_pid is not None and observed_pid > 0 and observed_pid != old_pid:
                    logger.info("Another replacement acquired the instance lock (pid=%d)", observed_pid)
                    _record_runtime_phase("instance_lock.exit_replaced", lock_path=lock_path,
                                          owner_pid=observed_pid)
                    lock_file.close()
                    sys.exit(0)
                if _attempt == 4 and old_pid is not None:
                    try:
                        os.kill(old_pid, sig.SIGKILL)
                        logger.info("Escalated to SIGKILL (pid=%d)", old_pid)
                    except (ProcessLookupError, PermissionError, NameError):
                        pass
                _attempt += 1
                if _attempt % 25 == 0:
                    logger.warning("Waiting for predecessor instance lock release (pid=%s)", old_pid)
                    _record_runtime_phase("instance_lock.waiting_release", lock_path=lock_path,
                                          predecessor_pid=old_pid)
                continue

    # Lock acquired — but a predecessor can release the flock before it has
    # fully exited. Treat unreaped zombies as already dead rather than as live
    # blocked apps, so the warning/SIGKILL path reflects real survivorship.
    if old_pid is not None and old_pid != current_pid and _is_process_alive(old_pid):
        logger.warning(
            "Predecessor pid=%d released lock but is still alive — sending SIGKILL",
            old_pid,
        )
        try:
            os.kill(old_pid, sig.SIGKILL)
            time.sleep(0.1)
        except (ProcessLookupError, PermissionError):
            pass

    lock_file.seek(0)
    lock_file.truncate()
    lock_file.write(str(current_pid))
    lock_file.flush()
    logger.info(
        "Single-instance guard acquired lock (pid=%d lock=%s)",
        current_pid,
        lock_path,
    )
    _record_runtime_phase("instance_lock.acquired", lock_path=lock_path)
    # Keep lock_file alive for process lifetime
    _acquire_instance_lock._lock_file = lock_file


def main() -> None:
    import signal

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    _install_crash_diagnostics()
    repaired_env_keys = _RUNTIME_LAUNCH_ENV_RECEIPT["repaired_env_keys"]
    if repaired_env_keys:
        logger.warning(
            "Repaired missing or stale selected-target env before runtime imports: %s",
            repaired_env_keys,
        )
    _record_runtime_phase(
        "process.start",
        launch_env_status=_RUNTIME_LAUNCH_ENV_RECEIPT["status"],
        launch_registry_path=_RUNTIME_LAUNCH_ENV_RECEIPT["registry_path"],
        launch_target_env_keys=_RUNTIME_LAUNCH_ENV_RECEIPT["target_env_keys"],
        launch_target_env_repaired_keys=repaired_env_keys,
        vad_enabled=vad_enabled(),
        vad_env=os.environ.get("SPOKE_VAD_ENABLED"),
    )

    zombie_sweep()
    _acquire_instance_lock()

    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

    delegate = SpokeAppDelegate.alloc().init()
    app.setDelegate_(delegate)

    # Clean shutdown on SIGTERM — uninstall event tap and remove status item
    # before dying so we don't leave a zombie tap or ghost menu bar icon
    from PyObjCTools import AppHelper

    def _cleanup_after_sigterm(signum, frame):
        lock_pid = "unavailable"
        try:
            with open(_LOCK_PATH, encoding="utf-8") as lock_file:
                lock_pid = lock_file.read().strip() or "empty"
        except OSError:
            pass
        logger.info(
            "Received SIGTERM — cleaning up (pid=%d ppid=%d cwd=%s lock_pid=%s)",
            os.getpid(),
            os.getppid(),
            os.getcwd(),
            lock_pid,
        )
        _record_runtime_phase("signal.sigterm", lock_pid=lock_pid)
        delegate._detector.uninstall()
        if hasattr(delegate, "_preview_warp_hud") and delegate._preview_warp_hud is not None:
            delegate._preview_warp_hud.cleanup()
        if hasattr(delegate, "_seam_pucker_hud") and delegate._seam_pucker_hud is not None:
            delegate._seam_pucker_hud.cleanup()
        if (
            hasattr(delegate, "_perceptasia_throughglass")
            and delegate._perceptasia_throughglass is not None
        ):
            delegate._perceptasia_throughglass.cleanup()
        if delegate._diaulos_switcher is not None:
            delegate._diaulos_switcher.cleanup()
        if delegate._menubar is not None:
            delegate._menubar.cleanup()
        # Remove heartbeat so next launch doesn't see us as a zombie.
        if hasattr(delegate, "_heartbeat"):
            delegate._heartbeat.remove()
        delegate._drain_delivery_receipts()
        NSApp.terminate_(None)

    def _handle_sigterm(signum, frame):
        # Python signals can interrupt submission while its locks are held.
        # Finish that stack before draining accepted jobs on the event loop.
        AppHelper.callAfter(_cleanup_after_sigterm, signum, None)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    AppHelper.runEventLoop()


if __name__ == "__main__":
    main()
