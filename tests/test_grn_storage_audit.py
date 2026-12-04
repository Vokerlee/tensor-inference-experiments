"""Independent GRN state audit rejects ratios even with refreshed identities."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import array_identity
from audit_grn_storage import check_call


def family_fixture(policy="shift468-t3"):
    import torch
    from timm.layers.grn import GlobalResponseNorm
    from grn_storage_context import evaluate

    torch.manual_seed(307)
    layer = GlobalResponseNorm(384).eval().requires_grad_(False)
    source = torch.randn(1, 3, 5, 384)
    with torch.inference_mode():
        _, record, arrays = evaluate(
            source, layer, "recomputed", group=128, policy_name=policy, sample=True
        )
    record["array_keys"] = {key: key for key in arrays}
    return record, arrays


@pytest.mark.parametrize(
    "policy",
    [
        "fine8",
        "uniform4",
        "uniform6",
        "direct4",
        "direct6",
        "uniform-shift4",
        "uniform-shift6",
        "linear468-t3",
        "shift468-t3",
        "prune2-t3",
        "hybrid4-prune2-t3",
        "packet468-t2",
        "packet468-t3",
        "packet468-t4",
        "cell468-t2",
        "cell468-t3",
        "cell468-t4",
    ],
)
def test_source_queries_and_byte_counts_have_an_independent_audit(policy):
    record, arrays = family_fixture(policy)
    assert check_call(record, arrays) == set(arrays)


@pytest.mark.parametrize(
    "field", ["mask", "statistics", "sample", "bytes", "histogram"]
)
def test_rehashed_source_poison_is_rejected(field):
    record, arrays = family_fixture()
    if field == "mask":
        arrays["source_coarse"][0] ^= 1
    elif field == "statistics":
        arrays["source_budget_family"][0, 0, 0] ^= 1
    elif field == "sample":
        arrays["sample_stored"][0, 0] += np.float32(0.1)
    elif field == "bytes":
        record["conditional_source_bytes"]["plane_offset_bytes"] += 4
    else:
        record["source_record"]["lossless_fine8_counts"]["signed_width_histogram"][
            0
        ] += 1
    record["array_identities"] = {
        key: array_identity(value) for key, value in arrays.items()
    }
    with pytest.raises(ValueError):
        check_call(record, arrays)


@pytest.mark.parametrize(
    "field", ["mode", "statistics", "sample", "scale_bytes", "widths"]
)
def test_packet_poison_is_rejected_even_with_new_array_hashes(field):
    record, arrays = family_fixture("packet468-t3")
    if field == "mode":
        arrays["source_packet_modes"][0, 0] ^= 1
    elif field == "statistics":
        arrays["source_packet_statistics"][0, 0, 0, 1] ^= 1
    elif field == "sample":
        arrays["sample_stored"][0, 0] += np.float32(0.125)
    elif field == "scale_bytes":
        record["conditional_source_bytes"]["scale_bytes"] *= 4
    else:
        record["source_record"]["selected_width_groups"]["4"] += 1
    record["array_identities"] = {
        key: array_identity(value) for key, value in arrays.items()
    }
    with pytest.raises(ValueError):
        check_call(record, arrays)


def test_packet_ledger_has_one_scale_and_tag_per128_not_per32():
    record, arrays = family_fixture("packet468-t3")
    assert check_call(record, arrays) == set(arrays)
    source = record["source_record"]
    layout = record["conditional_source_bytes"]
    assert source["groups"] == 45 and source["precision_cells"] == 180
    assert layout["scale_bytes"] == 180 and layout["width_tag_bytes"] == 45
    assert layout["compact_code_bytes"] == layout["padded_code_bytes"]
    assert sum(source["selected_width_values"].values()) == 15 * 384


def test_changed_normalization_ratio_cannot_hide_behind_updated_identity():
    state = np.ones((1, 1, 1, 32), dtype=np.float32)
    arrays = {
        "original_g": state.copy(),
        "changed_g": state.copy(),
        "selected_n": state / np.float32(1 + 1e-6),
    }
    record = {
        "shape": [1, 3, 5, 32],
        "array_keys": {name: name for name in arrays},
        "array_identities": {
            name: array_identity(value) for name, value in arrays.items()
        },
        "mode": "preserved",
        "used_original_statistics": True,
        "eps": 1e-6,
        "original_fp32_bytes": 15 * 32 * 4,
        "hypothetical_compact_int8_scale_bytes": 15 * (32 + 4),
        "hypothetical_padded_int8_scale_bytes": 15 * 260,
        "original_norm_state_bytes": 32 * 4,
        "grn_local_error_squared": 0,
        "grn_reference_squared_norm": 1,
    }
    assert check_call(record, arrays) == set(arrays)
    arrays["selected_n"] *= np.float32(0.9)
    record["array_identities"]["selected_n"] = array_identity(arrays["selected_n"])
    with pytest.raises(ValueError, match="ratio differs"):
        check_call(record, arrays)
