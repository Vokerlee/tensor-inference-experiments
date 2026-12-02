"""Frozen-source replay must expose real flags and reject changed source codes."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from block_scale_formats import encode
from probe_integer_observer_gating import probe
from test_paired_integer_observer import fixture


def test_probe_retains_real_source_flags_states_and_costs():
    geometry, _, _, _ = fixture(256)
    x = torch.zeros(2, 3, 256)
    x[0, 1, 7] = 1
    q, s = encode(x.reshape(2, 3, 1, 256), "linear")
    inp = {"source_fp32": x.numpy(), "codes": q.numpy(), "scales": s.numpy()}
    model = {
        "factor_delta": geometry.delta_factor.numpy(),
        "factor_source": geometry.source_factor.numpy(),
        "residual_factor": geometry.residual_factor.numpy(),
    }
    arrays, row = probe(inp, model, "ipot8-r12")
    assert row["dense_states_byte_identical"]
    assert arrays["nonzero_groups"].dtype == np.bool_
    assert int(arrays["nonzero_groups"].sum()) == 1
    assert row["gated_work"]["integer_component_squares"] == 512
    assert row["gated_work"]["observer_skipped_zero_groups"] == 5
    assert row["dense_work"]["integer_component_squares"] == 6 * 512
    inp["codes"][0, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="encoder replay"):
        probe(inp, model, "ipot8-r12")
