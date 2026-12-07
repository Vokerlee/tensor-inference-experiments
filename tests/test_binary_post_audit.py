from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_binary_post_rows import check_case
from binary_precision_selection import POLICIES, ROW_FIELDS
from cpu_sana_quantization import convolution
from post_control_rows import Recorder


def actual_case(tmp_path, mode, channels=256, outputs=256, *, constant=False):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels + outputs)
    values = (
        np.full((1, channels, 8, 8), -1, np.float32)
        if constant
        else rng.normal(size=(1, channels, 8, 8)).astype(np.float32)
    )
    weights = rng.normal(size=(outputs, channels, 3, 3)).astype(np.float32)
    recorder = Recorder(fields=ROW_FIELDS)
    sources = []
    _, work = convolution(
        torch.from_numpy(values).bfloat16(),
        weights,
        mode=mode,
        regions_per_batch=4,
        source_records=sources,
        post_trace=lambda locations, rows: recorder.add("conv", locations, rows),
    )
    row = dict(
        layer="conv",
        source_mode=mode,
        input_shape=[1, channels, 8, 8],
        output_shape=[1, outputs, 8, 8],
        source_batches=sources,
        work=work,
    )
    return dict(
        mode=mode,
        layers=[row],
        row_trace=recorder.save(tmp_path / "rows.npz", ["conv"]),
    )


@pytest.mark.parametrize("mode", POLICIES)
@pytest.mark.parametrize("channels,outputs", ((256, 512), (512, 256)))
def test_actual_binary_convolution_passes_independent_source_and_geometry_audit(
    tmp_path, mode, channels, outputs
):
    case = actual_case(tmp_path, mode, channels, outputs)
    counts = check_case(tmp_path / "report.json", case, 4)
    expected_source = 16 * 16 * (channels // 256)
    assert counts == dict(
        logical_rows_checked=expected_source * (outputs // 128),
        source_trace_rows_checked=expected_source,
    )


def test_zero_high_fine_rows_and_all_paid_frontend_counts_are_checked(tmp_path):
    case = actual_case(tmp_path, "binary9-s4-z0", constant=True)
    check_case(tmp_path / "report.json", case, 4)
    work = case["layers"][0]["work"]
    assert work["source_zero_high_fine_rows"] > 0
    for key in (
        "actual_encoding_values",
        "integer_query_values",
        "source_zero_high_fine_rows",
        "source_header_logical_bytes",
    ):
        corrupted = deepcopy(case)
        corrupted["layers"][0]["work"][key] = 0
        with pytest.raises(AssertionError):
            check_case(tmp_path / "report.json", corrupted, 4)
    corrupted = deepcopy(case)
    corrupted["row_trace"]["layers"][0]["batches"][0]["locations_yx"].reverse()
    with pytest.raises(AssertionError):
        check_case(tmp_path / "report.json", corrupted, 4)
