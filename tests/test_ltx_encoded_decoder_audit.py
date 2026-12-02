"""Independent geometry counters catch corrupted full-decoder evidence."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_ltx_encoded_decoder import check_weights, check_work
from encoded_convolution3d import convolution, prepare


@pytest.mark.parametrize("hybrid", [False, True])
def test_actual_odd_time_padded_outputs_match_independent_work_formulas(hybrid):
    torch.manual_seed(78127)
    channels = 256 if hybrid else 3
    values = torch.randn(1, channels, 5, 5, 7).bfloat16()
    weight = torch.randn(5, channels, 3, 3, 3)
    prepared = prepare(
        weight, "temporal-f2-spatial-sfc46" if hybrid else "spatial-sfc46"
    )
    output, stats = convolution(values, prepared, padding=(1, 1, 1), tile_batch=3)
    row = dict(
        input_shape=list(values.shape),
        input_dtype="torch.bfloat16",
        output_dtype="torch.bfloat16",
        native_dense_macs=output.numel() * channels * 27,
        mathematical_output_scalars=output.numel(),
        **stats
    )
    original = dict(input_shape=list(values.shape), output_shape=list(output.shape))
    label = "c256-hybrid" if hybrid else "spatial-sfc46"
    count = check_work(row, original, 3, label)
    assert count > 0
    for key in (
        "integer_partial_vectors",
        "prepared_weight_code_bytes",
        "maximum_patch_bytes",
        "tail_integer_partial_vectors",
    ):
        broken = dict(row)
        broken[key] += 1
        with pytest.raises(ValueError, match="geometry"):
            check_work(broken, original, 3, label)
    broken = dict(row, conditional_zero_gated_vectors=count + 1)
    with pytest.raises(ValueError, match="dense bound"):
        check_work(broken, original, 3, label)


def test_weight_proof_requires_both_representations_and_their_exact_identities():
    primary = {
        "weight_codes": {"sha256": "primary"},
        "weight_scales": {"sha256": "scale"},
    }
    tail = {"weight_codes": {"sha256": "tail"}, "weight_scales": {"sha256": "scale"}}
    known = {
        "layer": dict(
            channels=256,
            identities={"temporal-f2-spatial-sfc46": primary, "spatial-sfc46": tail},
        )
    }
    case = dict(
        case="c256-hybrid",
        calls=[dict(layer="layer")],
        weight_preparation=[
            dict(
                layer="layer",
                plans=[
                    dict(
                        scheme="temporal-f2-spatial-sfc46",
                        encoded_weight_identities=primary,
                    ),
                    dict(scheme="spatial-sfc46", encoded_weight_identities=tail),
                ],
            )
        ],
    )
    assert check_weights(case, known) == 4
    broken = deepcopy(case)
    broken["weight_preparation"][0]["plans"].pop()
    with pytest.raises(ValueError, match="inventory"):
        check_weights(broken, known)
    broken = deepcopy(case)
    broken["weight_preparation"][0]["plans"][0]["encoded_weight_identities"][
        "weight_codes"
    ]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="identities|weights"):
        check_weights(broken, known)
