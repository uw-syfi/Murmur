"""Check the Metal residual block against mlx-audio without loading a checkpoint."""

import pytest

mx = pytest.importorskip("mlx.core")
encoder = pytest.importorskip("mlx_audio.stt.models.vibevoice_asr.audio_encoder")


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("channels", [32, 64, 128, 256])
def test_causal_block_matches_reference_across_tile_boundary(channels):
    from murmur.models.vibevoice_metal.encoder import _block

    mx.random.seed(17)
    block = encoder.Block1D(channels, layer_scale_init_value=1.0)
    # Each batch starts with an empty causal history. The last tile is partial.
    x = mx.random.normal((2, 35, channels))
    expected = block(x)
    actual = _block(block, x)
    assert actual.shape == expected.shape
    assert mx.allclose(actual, expected, atol=2e-5, rtol=1e-5).item()


@pytest.mark.parametrize("kernel_options", [{}, {"megakernels": True}])
def test_prefill_selects_speech_encoder(monkeypatch, kernel_options):
    from unittest.mock import Mock

    from murmur.models.vibevoice import _prefill
    from murmur.models.vibevoice_metal import encoder as metal_encoder

    class ReachedPrompt(Exception):
        pass

    waveform = mx.zeros((1, 24000))
    model = Mock()
    model._preprocess_audio.return_value = waveform
    model._build_prompt_tokens.side_effect = ReachedPrompt
    fused = Mock()
    monkeypatch.setattr(metal_encoder, "encode_speech", fused)

    with pytest.raises(ReachedPrompt):
        _prefill(model, None, **kernel_options)

    if kernel_options:
        fused.assert_called_once_with(model, waveform)
        model.encode_speech.assert_not_called()
        speech = fused.return_value
    else:
        model.encode_speech.assert_called_once_with(waveform)
        fused.assert_not_called()
        speech = model.encode_speech.return_value
    model._build_prompt_tokens.assert_called_once_with(speech, 1.0)
