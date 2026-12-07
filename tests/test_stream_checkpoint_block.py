import json
from pathlib import Path
import sys

import pytest
from safetensors.torch import save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stream_checkpoint_block import BlockLoader


def checkpoint(path, tensors):
    save_file(tensors, path / "weights.safetensors")
    (path / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "weights.safetensors" for key in tensors}})
    )


def test_streamed_native_parameters_match_resident_forward(tmp_path):
    torch.manual_seed(8)
    native = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Linear(16, 8))
    checkpoint(tmp_path, native.state_dict())
    streamed = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Linear(16, 8))
    streamed.to_empty(device="meta")
    loader = BlockLoader(tmp_path, device="cpu")
    source = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    output = source
    for index, module in enumerate(streamed):
        loader.load(module, f"{index}.")
        with torch.no_grad():
            output = module(output)
        loader.release(module)
        assert all(p.is_meta for p in module.parameters())
    torch.testing.assert_close(output, native(source), rtol=0, atol=0)
    assert loader.resident_parameter_bytes == 0
    assert len(loader.tensor_hashes) == 4
    assert loader.peak_resident_parameter_bytes < loader.loaded_bytes


def test_failed_load_releases_already_materialized_parameters(tmp_path):
    checkpoint(tmp_path, {"weight": torch.ones(8, 8)})
    model = torch.nn.Linear(8, 8).to_empty(device="meta")
    loader = BlockLoader(tmp_path, device="cpu")
    with pytest.raises(KeyError):
        loader.load(model)
    assert all(p.is_meta for p in model.parameters())
    assert loader.resident_parameter_bytes == 0


def test_skipped_final_projection_remains_meta_and_close_releases(tmp_path):
    original = torch.nn.Linear(8, 8)
    checkpoint(tmp_path, original.state_dict())
    model = torch.nn.Linear(8, 8).to_empty(device="meta")
    loader = BlockLoader(tmp_path, device="cpu")
    loader.load(model, skip=("bias",))
    assert model.bias.is_meta and not model.weight.is_meta
    with pytest.raises(ValueError, match="already resident"):
        loader.load(model)
    loader.close()
    assert all(p.is_meta for p in model.parameters())


def test_wrong_shape_cannot_enter_native_module(tmp_path):
    checkpoint(tmp_path, {"weight": torch.ones(2, 8)})
    model = torch.nn.Linear(8, 8, bias=False).to_empty(device="meta")
    loader = BlockLoader(tmp_path, device="cpu")
    with pytest.raises(ValueError, match="shape/dtype"):
        loader.load(model)
    assert model.weight.is_meta and loader.resident_parameter_bytes == 0
