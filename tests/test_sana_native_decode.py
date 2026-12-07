from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sana_native_decode import comparison, decode, load_decoder_pipeline


def test_decoder_only_loading_preserves_native_scale_and_postprocess(tmp_path):
    import json

    from diffusers import AutoencoderDC, SanaSprintPipeline
    from safetensors.torch import save_file

    torch.manual_seed(321)
    reference = (
        AutoencoderDC(
            in_channels=3,
            latent_channels=2,
            attention_head_dim=2,
            encoder_block_types="ResBlock",
            decoder_block_types="ResBlock",
            encoder_block_out_channels=(4, 4),
            decoder_block_out_channels=(4, 4),
            encoder_layers_per_block=(1, 1),
            decoder_layers_per_block=(1, 1),
            encoder_qkv_multiscales=((), ()),
            decoder_qkv_multiscales=((), ()),
            encoder_out_shortcut=False,
            decoder_in_shortcut=False,
            upsample_block_type="interpolate",
            downsample_block_type="Conv",
            scaling_factor=0.41407,
        )
        .to(dtype=torch.bfloat16)
        .eval()
        .requires_grad_(False)
    )
    (tmp_path / "config.json").write_text(json.dumps(dict(reference.config)))
    save_file(reference.state_dict(), tmp_path / "diffusion_pytorch_model.safetensors")
    pipeline, loading = load_decoder_pipeline(tmp_path, device="cpu")
    original = SanaSprintPipeline(None, None, reference, None, None)
    latent = np.random.default_rng(42).normal(size=(1, 2, 2, 2)).astype(np.float32)
    with torch.inference_mode():
        scaled = torch.from_numpy(latent).bfloat16() / reference.config.scaling_factor
        expected = reference.decode(scaled, return_dict=False)[0]
        expected_pixels = original.image_processor.postprocess(
            expected, output_type="np"
        )
        raw, pixels, metadata = decode(pipeline, latent, height=4, width=4)
    np.testing.assert_array_equal(
        raw.view(np.uint32), expected.float().numpy().view(np.uint32)
    )
    np.testing.assert_array_equal(
        pixels.view(np.uint32), expected_pixels.view(np.uint32)
    )
    assert loading["encoder_parameters_remain_meta"]
    assert not loading["encoder_loaded"]
    assert all(p.is_meta for p in pipeline.vae.encoder.parameters())
    assert all(not p.is_meta for p in pipeline.vae.decoder.parameters())
    assert (
        metadata["cast_before_scale"] and not metadata["sigma_normalization_reapplied"]
    )
    assert metadata["vae_input_identity"]["shape"] == [1, 2, 2, 2]


def test_pixel_metrics_use_declared_unit_range_and_no_error_tensor_export():
    reference = np.array([0, 0.5, 1], np.float32)
    values = np.array([0, 0.25, 1], np.float32)
    result = comparison(values, reference, unit_range=True)
    assert result["sum_squared_error"] == 0.0625
    assert result["mean_squared_error"] == pytest.approx(0.0625 / 3)
    assert result["psnr_unit_range_db"] == pytest.approx(-10 * np.log10(0.0625 / 3))
    assert result["identical_value_fraction"] == pytest.approx(2 / 3)
    identical = comparison(reference, reference, unit_range=True)
    assert identical["psnr_unit_range_db"] is None
    assert identical["identical_word_fraction"] == 1
    with pytest.raises(ValueError):
        comparison(values + 1, reference, unit_range=True)
    with pytest.raises(ValueError):
        comparison(values.astype(np.float64), reference)
