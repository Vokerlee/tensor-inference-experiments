from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bounded_projection_refinement import weight_bank
from ltx_projection_quality import metrics, override_projections, projection
from post_affine_control import encode as encode8
from unsigned_affine9 import encode as encode9


@pytest.mark.parametrize(
    "mode", ("w8", "a8w8", "a9w8", "d4d-w8", "d4d-a8w8", "d4d-a9w8")
)
def test_projection_matches_one_group_independent_dense_integer_reference(mode):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.cuda.set_per_process_memory_fraction(0.5)
    torch.backends.cuda.matmul.allow_tf32 = False
    values = ((torch.arange(2 * 128 * 256).reshape(2, 128, 256) % 15 - 7) / 8).to(
        "cuda", torch.bfloat16
    )
    weights = ((torch.arange(128 * 256).reshape(128, 256) % 9 - 4) / 32).to(
        "cuda", torch.bfloat16
    )
    bias = (torch.arange(128) % 7 / 8).to("cuda", torch.bfloat16)
    actual, record = projection(values, weights, bias, mode=mode)
    inputs = values.float().cpu().numpy()
    transformed = mode.startswith("d4d-")
    quantizer = mode.removeprefix("d4d-")
    if transformed:
        inputs = np.stack(
            (np.float32(0.5) * (inputs[1] + inputs[0]), inputs[1] - inputs[0])
        )
    bank, scales = weight_bank(weights.float().cpu().numpy())
    if quantizer == "w8":
        # Dyadic source makes this particular dot exactly representable.
        expected = inputs.reshape(256, 256) @ bank[0].astype(np.float32)
    else:
        source = (
            encode9(inputs)
            if quantizer == "a9w8"
            else encode8(inputs, mode="zero-point8")
        )
        exact = (
            source.codes.reshape(256, 256).astype(np.int64)
            + source.centers.reshape(256, 1)
        ) @ bank[0].astype(np.int64)
        expected = np.multiply(
            exact.astype(np.float32), source.steps.reshape(256, 1), dtype=np.float32
        )
    expected = np.multiply(expected, scales[None], dtype=np.float32)
    expected = np.add(np.zeros_like(expected), expected, dtype=np.float32)
    if transformed:
        mean = expected[:128]
        half_delta = expected[128:] * np.float32(0.5)
        expected = np.concatenate((mean - half_delta, mean + half_delta))
    expected = np.add(expected, bias.float().cpu().numpy()[None], dtype=np.float32)
    expected = torch.from_numpy(expected.reshape(2, 128, 128)).to(torch.bfloat16)
    assert torch.equal(actual.cpu(), expected)
    assert record["executed_host_low_dot_calls"] == 1
    assert record["executed_host_high_dot_calls"] == int(quantizer == "a9w8")
    if quantizer == "a9w8":
        assert record["equivalent_a9_context_source_rows"] == 256
        assert (
            sum(
                record[name]
                for name in (
                    "equivalent_a9_high_seed_rows",
                    "equivalent_a9_exact_high_repeat_rows",
                    "equivalent_a9_zero_high_rows",
                )
            )
            == 256
        )


def test_projection_overrides_restore_descriptors_even_after_failure():
    first, second = torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)
    block = SimpleNamespace(
        attn1=SimpleNamespace(to_out=[first]),
        ff=SimpleNamespace(net=[None, None, second]),
    )
    model = SimpleNamespace(transformer_blocks=[block])
    assert "forward" not in first.__dict__
    original = first.forward
    with pytest.raises(RuntimeError, match="test failure"):
        with override_projections(model, "a8w8", []):
            assert first.forward != original
            raise RuntimeError("test failure")
    assert first.forward == original
    assert "forward" not in first.__dict__ and "forward" not in second.__dict__


def test_latent_norm_alone_can_hide_material_update_error():
    before = torch.tensor([1000.0, -1000.0])
    native_update = torch.tensor([0.02, -0.02])
    changed_update = 2 * native_update
    assert metrics(changed_update, native_update)["relative_l2"] == 1.0
    assert (
        metrics(before + changed_update, before + native_update)["relative_l2"] < 0.0001
    )
