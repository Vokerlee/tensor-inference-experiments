"""Independent evidence checks reject altered policies, seeds and counters."""

import copy
import hashlib
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ltx_adaptive_projection import (
    audit_call,
    checked_file,
    compare_fields,
    metrics,
)


def evidence():
    selected = np.array([[True, False], [False, True], [True, True], [False, False]])
    seed = int.from_bytes(
        hashlib.sha256(b"31:2:projection:0").digest()[:8], "little"
    ) & ((1 << 63) - 1)
    entry = {
        "input_shape": [1, 4, 257],
        "output_shape": [1, 4, 129],
        "mode": "adaptive-a8",
        "step": 2,
        "name": "projection",
        "row_batch": 4,
        "rounding": "sr16",
        "low_windows": 4,
        "total_windows": 8,
        "receiving_products": 4,
        "receiving_macs": 132612,
        "generated_rng_values": 2048,
        "useful_rng_source_values": 771,
        "baseline_k128_partial_vectors": 24,
        "proposed_k256_or_k128_partial_vectors": 20,
        "rows_with_any_low_panel": 3,
        "rows_with_all_low_panels": 1,
    }
    tensors = {
        "selected": selected,
        "gate": np.ones(129, dtype=np.float32),
        "scales": np.ones((4, 2), dtype=np.float32),
        "active": np.ones((4, 2), dtype=bool),
        "bound_squared": np.where(selected, 0.1, 1.0),
        "residual_panel_squared": np.ones((4, 2)),
        "batch_seeds": np.array([seed], dtype=np.int64),
    }
    return entry, tensors, {"activation_seed": 31, "local_tolerance": 0.5}


def test_mixed_policy_counts_tail_windows_and_dual_source_inventory():
    counters, inventory = audit_call(*evidence())
    assert counters["receiving_macs"] == 132612
    assert counters["proposed_k256_or_k128_partial_vectors"] == 20
    assert inventory == {
        "rows": 4,
        "any_low_rows": 3,
        "all_low_rows": 1,
        "mixed_rows": 2,
        "bf16_source_bytes": 2056,
        "dual_source_code_bytes": 2313,
    }


@pytest.mark.parametrize("format,scale", [("linear", 1.1), ("dyadic3", 1.125)])
def test_uniform_general_scale_evidence_keeps_code_width_and_zero_rng(format, scale):
    entry, tensors, settings = evidence()
    entry.update(
        mode="uniform-a8",
        rounding="rne",
        activation_format="int8",
        activation_scale_format=format,
        low_windows=8,
        receiving_products=2,
        generated_rng_values=0,
        useful_rng_source_values=0,
        proposed_k256_or_k128_partial_vectors=16,
        rows_with_any_low_panel=4,
        rows_with_all_low_panels=4,
    )
    settings.update(activation_format="int8", activation_scale_format=format)
    tensors.update(
        selected=np.ones((4, 2), dtype=bool),
        scales=np.full((4, 2), scale, dtype=np.float32),
        batch_seeds=np.array([-1], dtype=np.int64),
    )
    tensors.pop("bound_squared")
    tensors.pop("residual_panel_squared")
    counters, inventory = audit_call(entry, tensors, settings)
    assert counters["generated_rng_values"] == 0
    assert inventory["dual_source_code_bytes"] == 1028
    entry["mode"] = "adaptive-a8"
    with pytest.raises(ValueError, match="uniform INT8"):
        audit_call(entry, tensors, settings)


def test_mislabeled_dyadic_mantissa_cannot_pass_as_a_general_scale():
    entry, tensors, settings = evidence()
    entry.update(mode="uniform-a8", rounding="rne", activation_scale_format="dyadic3")
    settings["activation_scale_format"] = "dyadic3"
    tensors["selected"] = np.ones((4, 2), dtype=bool)
    tensors["scales"] = np.full((4, 2), 1.1, dtype=np.float32)
    with pytest.raises(ValueError, match="dyadic3 source grid"):
        audit_call(entry, tensors, settings)


def test_complete_row_mode_has_one_source_encoding_and_rechecks_allowed_fanout():
    entry, tensors, settings = evidence()
    tensors["selected"] = np.repeat(tensors["selected"].all(axis=1)[:, None], 2, axis=1)
    entry.update(
        selection_granularity="row",
        low_windows=2,
        useful_rng_source_values=257,
        proposed_k256_or_k128_partial_vectors=22,
        rows_with_any_low_panel=1,
    )
    settings["selection_granularity"] = "row"
    _, inventory = audit_call(entry, tensors, settings)
    assert inventory["mixed_rows"] == 0
    assert inventory["dual_source_code_bytes"] == 1799
    tensors["selected"][0] = True
    with pytest.raises(ValueError):
        audit_call(entry, tensors, settings)


def test_whole_row_budget_is_a_single_norm_contract_not_a_panel_predicate():
    entry, tensors, settings = evidence()
    tensors.update(
        bound_squared=np.array([[0.1], [1.0], [1.0], [1.0]]),
        residual_panel_squared=np.ones((4, 1)),
        selected=np.array(
            [[True, True], [False, False], [False, False], [False, False]]
        ),
    )
    entry.update(
        selection_granularity="row-bound",
        source_gather_policy="shared-row-fanout",
        materialized_source_gather_values=1028,
        low_windows=2,
        useful_rng_source_values=257,
        proposed_k256_or_k128_partial_vectors=22,
        rows_with_any_low_panel=1,
    )
    settings["selection_granularity"] = "row-bound"
    _, inventory = audit_call(entry, tensors, settings)
    assert inventory["mixed_rows"] == 0
    tensors["selected"][0, 1] = False
    with pytest.raises(ValueError):
        audit_call(entry, tensors, settings)


def test_wide_execution_counts_gpu_calls_without_removing_physical_panels():
    entry, tensors, settings = evidence()
    entry.update(
        selection_granularity="row-bound",
        receiving_layout="row-wide",
        source_gather_policy="shared-row-fanout",
        materialized_source_gather_values=1028,
        receiving_products=2,
        low_windows=2,
        useful_rng_source_values=257,
        proposed_k256_or_k128_partial_vectors=22,
        rows_with_any_low_panel=1,
    )
    settings.update(selection_granularity="row-bound", receiving_layout="row-wide")
    tensors.update(
        bound_squared=np.array([[0.1], [1.0], [1.0], [1.0]]),
        residual_panel_squared=np.ones((4, 1)),
        selected=np.array(
            [[True, True], [False, False], [False, False], [False, False]]
        ),
    )
    counters, _ = audit_call(entry, tensors, settings)
    assert counters["receiving_products"] == 2
    assert counters["total_windows"] == 8
    assert counters["baseline_k128_partial_vectors"] == 24
    entry["receiving_products"] = 4
    with pytest.raises(ValueError):
        audit_call(entry, tensors, settings)


@pytest.mark.parametrize("corruption", ["mask", "seed", "work", "grid", "norm"])
def test_corrupt_policy_evidence_is_rejected(corruption):
    entry, tensors, settings = evidence()
    if corruption == "mask":
        tensors["selected"][0, 0] = False
    elif corruption == "seed":
        tensors["batch_seeds"][0] += 1
    elif corruption == "work":
        entry["receiving_products"] += 1
    elif corruption == "grid":
        tensors["scales"][0, 0] = 0.75
    else:
        tensors["residual_panel_squared"][0, 0] = np.nan
    with pytest.raises(ValueError):
        audit_call(entry, tensors, settings)


def test_pixel_and_latent_metrics_distinguish_value_equality_and_signed_zero_bytes():
    actual = np.array([0.0, 1.0], dtype=np.float32)
    reference = np.array([-0.0, 0.0], dtype=np.float32)
    result = metrics(actual, reference)
    assert result["rmse"] == np.sqrt(0.5)
    assert result["relative_mse"] is None
    identical = metrics(actual[:1], reference[:1], latent=True)
    assert identical["identical"] and not identical["identical_bytes"]
    recorded = copy.deepcopy(result)
    recorded["rmse"] += 0.01
    with pytest.raises(ValueError):
        compare_fields(result, recorded)


def test_hash_and_path_checks_reject_corrupt_or_external_evidence(tmp_path):
    path = tmp_path / "entry.bin"
    path.write_bytes(b"first")
    sha = hashlib.sha256(b"first").hexdigest()
    assert checked_file(tmp_path, path.name, sha) == path
    path.write_bytes(b"second")
    with pytest.raises(ValueError):
        checked_file(tmp_path, path.name, sha)
    with pytest.raises(ValueError):
        checked_file(tmp_path, "../entry.bin", sha)
