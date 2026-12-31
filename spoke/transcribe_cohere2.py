"""Local Cohere Transcribe 2. The MLX Audio runtime lives only in the worker."""

from contextlib import contextmanager
import io
import os
from pathlib import Path
import threading
import wave

from .dedup import repair_ontology_terms
from .inference_process import InferenceProcess
from .transcribe_local import _huggingface_hub_cache_dir
from .transcription_prompt import TranscriptionPromptProvider


COHERE2_MODEL = "mlx-community/cohere-transcribe-2.0-bf16"
_REVISION = "238024eb52ebbcdda2d2aa90dc5c6bc8f178106b"


def _snapshot():
    hub = os.environ.get("HF_HUB_CACHE") or _huggingface_hub_cache_dir()
    return (Path(hub).expanduser() / ("models--" + COHERE2_MODEL.replace("/", "--"))
            / "snapshots" / _REVISION)


class Cohere2Client:
    _model = COHERE2_MODEL
    supports_cancellation = True

    @staticmethod
    def available():
        python = Path(os.environ.get("SPOKE_COHERE2_PYTHON", ""))
        if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
            return False
        snapshot = _snapshot()
        return all((snapshot / name).is_file() for name in (
            "config.json", "processor_config.json", "model.safetensors", "tokenizer.json"))

    def __init__(self):
        self._worker = InferenceProcess(
            __name__, "_Cohere2Decoder", {"snapshot": str(_snapshot())},
            python=os.environ["SPOKE_COHERE2_PYTHON"],
        )
        self._scope = threading.local()
        self._worker_receipt = None
        self.is_loaded = False

    @contextmanager
    def cancellation_scope(self):
        previous = getattr(self._scope, "generation", None)
        self._scope.generation = self._worker.generation
        try:
            yield
        finally:
            self._scope.generation = previous

    def _call(self, method, *args):
        self._worker_receipt = None
        self.is_loaded = False
        response = self._worker.call(method, *args, generation=getattr(self._scope, "generation", None))
        self._worker_receipt = {**response["worker"], "effective": response["effective"]}
        self.is_loaded = response["loaded"]
        if response.get("error"):
            raise RuntimeError(response["error"])
        return response["value"]

    def prepare(self):
        self._call("prepare")

    def transcribe(self, wav_bytes):
        return self._call("transcribe", wav_bytes)

    def cancel(self):
        self.is_loaded = False
        return self._worker.cancel()

    unload = close = cancel


class _Cohere2Decoder:
    _model = COHERE2_MODEL

    def __init__(self, snapshot):
        self._model_path = snapshot
        self._decoder = None
        self._prompt_provider = TranscriptionPromptProvider.from_environment()
        self._last_prompt_receipt = None

    @property
    def is_loaded(self):
        return self._decoder is not None

    def prepare(self):
        if self.is_loaded:
            return
        import mlx.core as mx
        from mlx_audio.stt import load
        from mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2 import Model

        if not Path(self._model_path).is_dir():
            raise FileNotFoundError(f"Cohere 2 snapshot missing: {self._model_path}")
        decoder = load(self._model_path, strict=True)
        if not isinstance(decoder, Model):
            raise RuntimeError(f"Expected Cohere ASR v2, got {type(decoder)}")
        mx.eval(decoder.parameters())
        mx.synchronize()
        self._decoder = decoder
        self.last_route = {
            "decoder": type(decoder).__module__, "device": str(mx.default_device()),
            "language": "en", "transcript_mode": "verbatim",
            "decode_timeout": None, "fallback": None,
        }

    def transcribe(self, wav_bytes):
        import numpy as np

        self._last_prompt_receipt = None
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                raise ValueError("Cohere 2 requires 16 kHz mono PCM16")
            count = wav.getnframes()
            frames = wav.readframes(count)
            if not count or len(frames) != 2 * count:
                raise ValueError("Missing or incomplete Cohere 2 audio")
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        self.prepare()
        # V2 accepts control tokens only, not a vocabulary prompt.
        self._last_prompt_receipt = self._prompt_provider.resolve().receipt(
            supported=False, payload_constructed=False, submission_attempted=False,
            runtime_accepted=None,
        )
        # MLX Audio subtracts the prompt from the decoder's native context.
        result = self._decoder.generate(
            audio, language="en", transcript_mode="verbatim", word_timestamps=False,
            max_tokens=self._decoder.config.decoder_config["max_position_embeddings"],
        )
        return repair_ontology_terms(result.text.strip())
