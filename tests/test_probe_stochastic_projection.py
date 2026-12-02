"""Realized stochastic codes agree with independent small linear references."""

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_stochastic_projection import diagnostic_call, panel_squared


def test_realized_codes_reconstruct_local_errors_without_changing_source():
    source = np.array([[0.2, -0.3, 1.7], [0.0, 0.0, 0.0]], dtype=np.float64)
    weight = np.array([[1.0, -2.0], [3.0, 0.5], [-1.0, 4.0]])
    gate = np.array([[0.6, -1.2]])
    data = {"source_rows": source.copy(), "skip_rows": np.ones((2, 2)), "gate": gate}
    result = diagnostic_call(
        data,
        weight,
        generator=torch.Generator("cpu").manual_seed(483),
        draws=4,
        device="cpu",
    )
    np.testing.assert_array_equal(data["source_rows"], source)
    np.testing.assert_allclose(
        result["reference_projection"], source @ weight, rtol=0, atol=1e-14
    )
    expanded = np.repeat(result["source_scales"], 256, axis=1)[:, :3]
    for draw, codes in enumerate(result["sr16_codes"]):
        delta = ((codes * expanded) @ weight - source @ weight) * gate
        np.testing.assert_allclose(
            result["sr16_gated_error_panel_squared"][draw],
            panel_squared(delta),
            rtol=0,
            atol=1e-14,
        )
        assert not codes[1].any()


def test_panel_norms_keep_a_partial_output_tail():
    values = np.ones((2, 129))
    np.testing.assert_array_equal(panel_squared(values), [[128, 1], [128, 1]])
