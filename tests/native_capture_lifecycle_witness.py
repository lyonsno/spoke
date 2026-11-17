"""Exercise production startup completion through the installed Cocoa bridge."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from unittest.mock import MagicMock, patch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--expected-digest", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--visual-out", type=Path)
    parser.add_argument("--metal-completion", action="store_true")
    args = parser.parse_args()
    root = args.repo_root.resolve()
    report = {"passed": False, "phase": "source", "repo_root": str(root)}
    release = threading.Event()
    cap = None
    pill = None
    visual_window = None
    try:
        sources = [root / p for p in ("spoke/__main__.py", "spoke/capture.py", "spoke/handsfree.py",
                                     "spoke/glow.py", "spoke/overlay.py",
                                     "spoke/fullscreen_compositor.py", "spoke/metal_warp.py",
                                     "spoke/presentation_timing.py")]
        report["source_digest"] = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
        assert report["source_digest"] == args.expected_digest, "capture source digest mismatch"
        sys.path.insert(0, str(root))
        os.environ["SPOKE_VAD_ENABLED"] = "0"
        os.environ["SPOKE_MODEL_PREFERENCES_PATH"] = str(args.out.parent / "preferences.json")
        os.environ.pop("SPOKE_LAUNCH_TARGET_ID", None)
        report["phase"] = "bridge"
        import objc
        from Foundation import NSDate, NSRunLoop
        from spoke import (__main__ as mod, capture, handsfree, glow, overlay,
                           fullscreen_compositor, metal_warp, presentation_timing)
        assert [Path(m.__file__).resolve() for m in (
            mod, capture, handsfree, glow, overlay, fullscreen_compositor,
            metal_warp, presentation_timing)] == sources
        report["bridge_version"] = objc.__version__
        report["effective_modules"] = [str(p) for p in sources]
        d = objc.super(mod.SpokeAppDelegate, mod.SpokeAppDelegate.alloc()).init()
        cap = d._capture = capture.AudioCapture()
        for name, value in {"_models_ready": True, "_mic_ready": True,
                "_manual_hold_active": False, "_transcribing": False, "_tray_active": False,
                "_recovery_text": None, "_command_overlay": None, "_tts_client": None,
                "_glow": None, "_overlay": None, "_diaulos_switcher": None,
                "_handsfree": None, "_whisper_backend": "local", "_preview_active": False}.items():
            setattr(d, name, value)
        d._menubar = MagicMock()
        d._glow = MagicMock()
        def show_glow():
            assert cap._start_future is not None, "graphics ran before capture was admitted"
            report["capture_admitted_before_graphics"] = True
        d._glow.show.side_effect = show_glow
        d._detector = MagicMock(_enter_held=False, _shift_at_press=False, _shift_latched=False)
        preview = threading.Event()
        d._preview_loop = lambda token: preview.set()
        entered = threading.Event()
        caller = threading.get_ident()
        stream = MagicMock()

        def open_stream(**kwargs):
            entered.set()
            assert threading.get_ident() != caller, "native open ran on AppKit caller"
            assert release.wait(10), "fixture release was not delivered"
            return stream

        def run_until(predicate):
            deadline = time.monotonic() + 10
            while not predicate() and time.monotonic() < deadline:
                NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.01))
            assert predicate(), "native completion was not delivered"

        with patch.object(capture.sd, "InputStream", side_effect=open_stream):
            report["phase"] = "pending_open"
            d._on_hold_start()
            assert entered.wait(10)
            assert d._manual_capture_start_pending and not d._preview_active
            assert not any(c.args == (True,) for c in d._menubar.set_recording.call_args_list)
            release.set()
            report["phase"] = "native_completion"
            run_until(lambda: not d._manual_capture_start_pending)
            assert d._manual_hold_active and d._preview_active and preview.wait(10)
            assert d._menubar.set_recording.call_args.args == (True,)
            report["pending_and_completion_passed"] = True
            report["phase"] = "stale_completion"
            token = d._manual_capture_start_generation
            d._manual_capture_start_generation += 1
            d._manual_hold_active = False
            before = list(d._menubar.set_recording.call_args_list)
            delivered = threading.Event()

            def send_stale():
                d.performSelectorOnMainThread_withObject_waitUntilDone_(
                    "manualCaptureStarted:", (token, cap._start_future), True)
                delivered.set()
            worker = threading.Thread(target=send_stale, daemon=True)
            worker.start()
            run_until(delivered.is_set)
            worker.join()
            assert d._menubar.set_recording.call_args_list == before
            report["stale_completion_ignored"] = True
            cap.stop()
            assert cap._teardown_complete.wait(10)
            report["phase"] = "handsfree_completion"
            hf = d._handsfree = handsfree.HandsFreeController(d)
            hf.on_state_change = d._on_handsfree_state_change
            with patch("spoke.inject.save_pasteboard", return_value=None):
                hf._start_dictating()
            run_until(lambda: hf._capture_start_future is None)
            assert hf.is_dictating and cap.is_recording
            assert d._menubar.set_recording.call_args.args == (True,)
            hf._stop_dictation_capture()
            report["handsfree_completion_passed"] = True
            report["phase"] = "persistent_glow_release"
            import numpy as np
            from spoke.audio_spool import AudioSpool, AudioSpoolConfig
            spool = d._audio_spool = AudioSpool(AudioSpoolConfig(root=args.out.parent / "fixture-audio"))
            d._handsfree = None
            d._local_mode = False
            d._transcription_token = d._parallel_insert_token = 0
            d._transcribe_worker = d._parallel_insert_worker = lambda *args, **kwargs: None
            broken = d._glow = glow.GlowOverlay.alloc().initWithScreen_(None)
            broken._window = MagicMock()
            broken._glow_layer = MagicMock()
            broken._glow_layer.presentationLayer.return_value = None
            broken._glow_layer.opacity.return_value = 0.0
            broken._glow_layer.setOpacity_.side_effect = RuntimeError("persistent native glow-layer failure")
            broken._dim_layer = None
            samples = np.linspace(-0.2, 0.2, 1024, dtype=np.float32).reshape(-1, 1)
            retained = []
            with patch.object(glow, "_sample_screen_brightness", return_value=0.5):
                for _ in range(2):
                    prior = {r["capture_id"] for r in spool.list_recordings()}
                    d._on_hold_start()
                    run_until(lambda: not d._manual_capture_start_pending)
                    assert cap.is_recording and d._manual_capture_owned
                    broken._fade_in_until = 0
                    d.amplitudeUpdate_(0.1)
                    cap._audio_callback(samples, len(samples), None, None)
                    expected_audio = cap.get_buffer()
                    assert len(expected_audio) > 44
                    d._on_hold_end()
                    assert not cap.is_recording and not d._manual_capture_owned
                    assert not d._manual_hold_active
                    assert cap._teardown_complete.wait(10)
                    added = [r for r in spool.list_recordings() if r["capture_id"] not in prior]
                    assert len(added) == 1
                    capture_id = added[0]["capture_id"]
                    actual_audio = spool.read_recording_audio(capture_id)
                    assert actual_audio == expected_audio
                    assert added[0]["preserve_audio"] is True
                    retained.append({"capture_id": capture_id, "bytes": len(actual_audio),
                                     "sha256": hashlib.sha256(actual_audio).hexdigest()})
            report["persistent_glow_release_and_retry_passed"] = True
            report["retained_fixture_audio"] = retained
            report["phase"] = "history_glow_cleanup"
            from contextlib import nullcontext
            from types import SimpleNamespace
            from spoke.inference_process import InferenceControl, InferenceCancelled
            client = SimpleNamespace(supports_cancellation=True, cancel=MagicMock(),
                                     cancellation_scope=nullcontext)
            control = d._inference_control = InferenceControl()
            d._client = client
            d._dictation_delivery_records = lambda: ()
            removals_before = broken._window.orderOut_.call_count
            returned = False
            try:
                with control.context(None, client):
                    assert d._history_can_take_over()
                    returned = d._cancel_transcription_for_recovery()
            except InferenceCancelled:
                pass
            assert returned is True, "History cancellation did not reach replacement admission"
            client.cancel.assert_called_once_with()
            removals_after = broken._window.orderOut_.call_count
            report["history_glow_window_removals"] = {
                "before": removals_before, "after": removals_after,
            }
            assert removals_after == removals_before + 1, (
                "History did not request fresh glow window removal")
            assert not d._transcribing
            report["history_glow_cleanup_passed"] = True
        report["phase"] = "pill_animation_bridge"
        from Quartz import CALayer
        pill = overlay.TranscriptionOverlay.alloc().initWithScreen_(None)
        pill._window = MagicMock()
        layer = CALayer.alloc().init()
        pill._wrapper_view = SimpleNamespace(layer=lambda: layer)
        pill._start_fade_out(duration=0.01)
        animation = layer.animationForKey_("spoke.preview.opacity")
        assert animation is not None and animation.keyPath() == "opacity"
        assert animation.fromValue() == 1.0 and animation.toValue() == 0.0
        assert abs(animation.duration() - 0.01) < 1e-9
        completion_timer = pill._fade_timer
        assert completion_timer.isValid()
        report["pill_animation"] = {
            "duration": animation.duration(), "from": animation.fromValue(),
            "to": animation.toValue(),
        }
        run_until(lambda: pill._fade_timer is None)
        assert not completion_timer.isValid()
        report["pill_animation"]["timer_valid_after_completion"] = False
        pill._window.orderOut_.assert_called_once_with(None)
        report["installed_pill_animation_passed"] = True
        if args.metal_completion:
            report["phase"] = "native_metal_completion"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            import ctypes
            metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
            metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
            pointer = metal.MTLCreateSystemDefaultDevice()
            assert pointer, "Native Metal device unavailable"
            device = objc.objc_object(c_void_p=pointer)
            queue = device.newCommandQueue()
            command = queue.commandBuffer()
            statuses = []
            presentation_timing._attach_native_object_handler(
                command, "addCompletedHandler:", lambda current: statuses.append(int(current.status())))
            command.commit()
            run_until(lambda: bool(statuses))
            assert statuses == [4], "Native empty Metal command did not complete successfully"
            report["native_metal_completion"] = {
                "class": type(command).__name__, "device": str(device.name()), "statuses": statuses,
            }
        if args.visual_out is not None:
            report["phase"] = "native_visual_setup"
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            import AppKit as AK
            from Quartz import CATransaction
            app = AK.NSApplication.sharedApplication()
            app.setActivationPolicy_(AK.NSApplicationActivationPolicyProhibited)
            app.finishLaunching()
            screen = AK.NSScreen.mainScreen()
            assert screen is not None, "No native display available"
            class IsolatedWindow:
                def __init__(self, window):
                    self.window = window
                def setAlphaValue_(self, value):
                    self.window.setAlphaValue_(0.0)
                def __getattr__(self, name):
                    return getattr(self.window, name)
            pill._cancel_fade()
            pill = overlay.TranscriptionOverlay.alloc().initWithScreen_(screen)
            with patch.object(overlay, "_start_overlay_fill_worker", lambda work: work()):
                pill.setup()
            visual_window = pill._window
            visual_window.setAlphaValue_(0.0)
            visual_window.setIgnoresMouseEvents_(True)
            visual_window.setLevel_(-1000)
            pill._window = IsolatedWindow(visual_window)
            pill._publish_preview_compositor_snapshot = lambda **kwargs: False
            pill.show()
            pill._cancel_fade()
            pill._set_text_view_content("A dictation begins.")
            pill._text_view.setTextColor_(
                AK.NSColor.colorWithSRGBRed_green_blue_alpha_(1, 1, 1, overlay._TEXT_ALPHA_MAX))
            run_until(lambda: pill._fill_layer.contents() is not None)
            wrapper = pill._wrapper_view
            wrapper.displayIfNeeded()
            pill._text_view.displayIfNeeded()
            width, height = int(wrapper.bounds().size.width), int(wrapper.bounds().size.height)
            args.visual_out.mkdir(parents=True, exist_ok=True)
            frames = {}
            for name, opacity in (("rest", 1.0), ("quarter", 0.25), ("hidden", 0.0)):
                report["phase"] = "native_visual_" + name
                args.out.write_text(json.dumps(report, indent=2) + "\n")
                pill._set_pill_opacity(opacity)
                CATransaction.flush()
                bitmap = AK.NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
                    None, width, height, 8, 4, True, False,
                    AK.NSDeviceRGBColorSpace, width * 4, 32)
                graphics = AK.NSGraphicsContext.graphicsContextWithBitmapImageRep_(bitmap)
                wrapper.layer().renderInContext_(graphics.CGContext())
                raw = bytes(bitmap.bitmapData())
                alphas = raw[3::4]
                occupied = sum(value != 0 for value in alphas)
                assert (occupied > 0) == (opacity > 0), "Native pill pixels do not follow wrapper opacity"
                path = args.visual_out / (name + ".png")
                png = bitmap.representationUsingType_properties_(AK.NSBitmapImageFileTypePNG, {})
                assert png and png.writeToFile_atomically_(str(path), True), "Native PNG was not written"
                frames[name] = {"path": str(path), "occupied_pixels": occupied,
                                "max_alpha": max(alphas), "size": [width, height]}
            assert 0 < frames["quarter"]["max_alpha"] < frames["rest"]["max_alpha"]
            report["visual"] = {"route": "native-wrapper-layer-static-snapshot",
                                "bitmap_scale": 1, "frames": frames,
                                "window_alpha": visual_window.alphaValue(),
                                "native_window_is_key": bool(visual_window.isKeyWindow())}
            assert visual_window.alphaValue() == 0 and not visual_window.isKeyWindow()
        report.update(passed=True, phase="complete")
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        release.set()
        try:
            if pill is not None:
                pill._cancel_fade()
            if visual_window is not None:
                visual_window.orderOut_(None)
            if cap is not None:
                cap.stop()
                assert cap._teardown_complete.wait(10), "fixture teardown did not finish"
        except BaseException as exc:
            report.update(passed=False, cleanup_error=f"{type(exc).__name__}: {exc}")
        finally:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
