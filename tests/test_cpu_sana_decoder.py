"""Prefix loading must omit encoder parameters and preserve decoder execution."""

import json
from pathlib import Path
import sys

import pytest
from safetensors.torch import save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cpu_sana_decoder import load_decoder, load_prefix


def test_meta_prefix_loading_assigns_only_expected_bf16_state(tmp_path):
    path = tmp_path / "model.safetensors"
    weight = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 11
    save_file(
        {
            "decoder.weight": weight,
            "decoder.bias": torch.ones(3),
            "encoder.large": torch.ones(100),
        },
        path,
    )
    with torch.device("meta"):
        model = torch.nn.Linear(4, 3)
    info = load_prefix(model, path)
    assert info["loaded_tensors"] == 2 and info["assigned_state_bytes"] == 30
    assert not info["encoder_loaded"]
    assert torch.equal(model.weight, weight.bfloat16())
    assert not model.weight.requires_grad


def test_real_small_dc_decoder_matches_full_autoencoder_decode(tmp_path):
    from diffusers import AutoencoderDC

    torch.set_num_threads(2)
    torch.manual_seed(71)
    model = AutoencoderDC(
        in_channels=3,
        latent_channels=4,
        attention_head_dim=8,
        encoder_block_types="ResBlock",
        decoder_block_types="ResBlock",
        encoder_block_out_channels=(8, 16),
        decoder_block_out_channels=(8, 16),
        encoder_layers_per_block=(1, 1),
        decoder_layers_per_block=(1, 1),
        encoder_qkv_multiscales=((), ()),
        decoder_qkv_multiscales=((), ()),
        upsample_block_type="interpolate",
    )
    (tmp_path / "config.json").write_text(json.dumps(dict(model.config)))
    save_file(model.state_dict(), tmp_path / "diffusion_pytorch_model.safetensors")
    decoder, info = load_decoder(tmp_path)
    model = model.bfloat16().eval()
    values = torch.randn(1, 4, 4, 4).bfloat16()
    with torch.inference_mode():
        expected = model.decode(values, return_dict=False)[0]
        actual = decoder(values)
    assert torch.equal(expected.view(torch.int16), actual.view(torch.int16))
    assert info["parameter_values"] == sum(
        p.numel() for p in model.decoder.parameters()
    )


@pytest.mark.parametrize("bad", ("missing", "extra", "shape"))
def test_incompatible_decoder_state_rejected(tmp_path, bad):
    path = tmp_path / "bad.safetensors"
    data = {"decoder.weight": torch.zeros(3, 4), "decoder.bias": torch.zeros(3)}
    if bad == "missing":
        del data["decoder.bias"]
    elif bad == "extra":
        data["decoder.other"] = torch.ones(1)
    else:
        data["decoder.weight"] = torch.zeros(4, 3)
    save_file(data, path)
    with torch.device("meta"):
        model = torch.nn.Linear(4, 3)
    with pytest.raises(ValueError):
        load_prefix(model, path)
