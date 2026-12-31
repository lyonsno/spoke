import io
from types import SimpleNamespace
from unittest.mock import Mock
import wave

import numpy as np
import pytest

from spoke.transcribe_cohere2 import _Cohere2Decoder


def _wav(samples, rate=16000):
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(samples.astype("<i2").tobytes())
    return data.getvalue()


def test_complete_wave_and_verbatim_output_across_chunk_boundary():
    samples = np.zeros(36 * 16000, dtype=np.int16)
    samples[[0, 300000, -1]] = [-32768, 17, 32767]
    client = _Cohere2Decoder("fixture")
    model = client._decoder = Mock()
    model.config.decoder_config = {"max_position_embeddings": 4096}
    model.generate.return_value = SimpleNamespace(text="  Yes, yes, yes. The last word.  ")
    assert client.transcribe(_wav(samples)) == "Yes, yes, yes. The last word."
    model.generate.assert_called_once()
    audio, = model.generate.call_args.args
    np.testing.assert_array_equal(audio, samples.astype(np.float32) / 32768.0)
    options = model.generate.call_args.kwargs
    assert options["transcript_mode"] == "verbatim"
    assert options["language"] == "en"
    assert options["max_tokens"] == 4096
    assert not options["word_timestamps"]


def test_wrong_rate_and_short_read_do_not_reach_decoder():
    samples = np.ones(160, dtype=np.int16)
    client = _Cohere2Decoder("fixture")
    with pytest.raises(ValueError, match="16 kHz"):
        client.transcribe(_wav(samples, rate=8000))
    with pytest.raises(ValueError, match="incomplete"):
        client.transcribe(_wav(samples)[:-2])
    assert not client.is_loaded


def test_unprompted_output_uses_spoke_spelling_without_rewriting_restarts():
    client = _Cohere2Decoder("fixture")
    model = client._decoder = Mock()
    model.config.decoder_config = {"max_position_embeddings": 4096}
    model.generate.return_value = SimpleNamespace(text="I, I said epistaxis.")
    assert client.transcribe(_wav(np.ones(160))) == "I, I said Epístaxis."
    assert client._last_prompt_receipt["supported"] is False
    assert client._last_prompt_receipt["submission_attempted"] is False


def test_worker_ignores_parent_python_home_and_reports_invalid_audio(monkeypatch, tmp_path):
    import sys
    from spoke.transcribe_cohere2 import COHERE2_MODEL, Cohere2Client

    monkeypatch.setenv("SPOKE_COHERE2_PYTHON", sys.executable)
    monkeypatch.setenv("PYTHONHOME", str(tmp_path))
    client = Cohere2Client()
    try:
        with pytest.raises(RuntimeError, match="16 kHz"):
            client.transcribe(_wav(np.ones(160), rate=8000))
        assert client._worker_receipt["python"] == sys.executable
        assert client._worker_receipt["effective"]["model"] == COHERE2_MODEL
        assert not client.is_loaded
    finally:
        client.close()
    assert client._worker.pid is None
