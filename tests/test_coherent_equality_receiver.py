"""Equal-code reconstruction retains original encodings and full inverse words."""

import copy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent46_receiver import prepare, replay


@pytest.mark.parametrize("format", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("kind", ["random", "replicated", "zero"])
def test_native_equal_rows_match_original_codes_scales_and_final_words(format, kind):
    torch.set_num_threads(2)
    rng = np.random.default_rng(2163)
    patches = rng.standard_normal((3, 257, 6, 6), dtype=np.float32) * 0.125
    if kind == "replicated":
        coarse = rng.standard_normal((3, 257, 4, 4), dtype=np.float32) * 0.125
        patches = np.repeat(np.repeat(coarse, 2, axis=-1), 2, axis=-2)[
            :, :, 1:7, 1:7
        ].copy()
    if kind == "zero":
        patches[:] = 0
    patches = torch.from_numpy(patches).bfloat16().float().numpy()
    weight = (
        torch.from_numpy(
            rng.standard_normal((129, 257, 3, 3), dtype=np.float32) * 0.125
        )
        .bfloat16()
        .float()
        .numpy()
    )
    prepared = prepare(weight, weight_guard="sum-aware")
    settings = dict(
        source_guard="sum-aware",
        state_format=format,
        inverse_layout="ordered-column-rows",
        record_source_rows=True,
    )
    baseline = replay(patches, prepared, **settings)
    result = replay(patches, prepared, **settings, reconstruct_equal_rows=True)
    np.testing.assert_array_equal(
        result.output.view(np.uint32), baseline.output.view(np.uint32)
    )
    before, after = (
        copy.deepcopy(baseline.source_statistics),
        copy.deepcopy(result.source_statistics),
    )
    for old_group, new_group in zip(before, after, strict=True):
        for orbit in new_group["orbits"]:
            orbit.pop("reconstructed_rows", None)
        for old_panel, new_panel in zip(
            old_group["panels"], new_group["panels"], strict=True
        ):
            for old_orbit, new_orbit in zip(
                old_panel["orbits"], new_panel["orbits"], strict=True
            ):
                assert (
                    new_orbit["issued_vectors_by_piece"][:2]
                    == old_orbit["issued_vectors_by_piece"][:2]
                )
                new_orbit["issued_vectors_by_piece"] = old_orbit[
                    "issued_vectors_by_piece"
                ]
    assert before == after
    assert (
        result.work["issued_vectors"] + result.work["elided_third_vectors"]
        == baseline.work["issued_vectors"]
    )
    for key in (
        "scalar_scale_multiplies",
        "coordinate_state_read_bytes",
        "coordinate_state_write_bytes",
        "coordinate_state_initialization_bytes",
        "packed_inverse_scalar_additions",
        "current_range_values",
        "source_code_values",
        "source_scale_values",
        "prepared_bank_payload_bytes",
    ):
        assert result.work[key] == baseline.work[key]
    if kind == "zero":
        assert result.work["elided_third_vectors"] == 0
    if kind == "replicated":
        assert result.work["elided_third_vectors"] > 0
