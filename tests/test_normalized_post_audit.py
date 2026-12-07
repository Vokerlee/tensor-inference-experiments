from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_cpu_sana_post_controls import NORMALIZED_MODES, check_layer, check_row_trace
from cpu_sana_quantization import convolution
from post_control_rows import Recorder


def actual_case(tmp_path, mode, channels=256, outputs=256):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels + outputs)
    data = rng.normal(size=(1, channels, 8, 8)).astype(np.float32)
    data[:, 0] *= 30
    weights = rng.normal(size=(outputs, channels, 3, 3)).astype(np.float32)
    sources, recorder = [], Recorder()
    _, work = convolution(
        torch.from_numpy(data).bfloat16(),
        weights,
        mode=mode,
        regions_per_batch=4,
        source_records=sources,
        post_trace=lambda locations, rows: recorder.add("conv", locations, rows),
    )
    layer = dict(
        layer="conv",
        input_shape=[1, channels, 8, 8],
        output_shape=[1, outputs, 8, 8],
        source_mode=mode,
        work=work,
        source_batches=sources,
    )
    trace = recorder.save(tmp_path / "rows.npz", ["conv"])
    return dict(mode=mode, row_trace=trace, layers=[layer])


@pytest.mark.parametrize("mode", NORMALIZED_MODES)
@pytest.mark.parametrize("channels,outputs", ((256, 512), (512, 256)))
def test_actual_normalized_convolution_has_independently_consistent_rows_and_work(
    tmp_path, mode, channels, outputs
):
    case = actual_case(tmp_path, mode, channels, outputs)
    assert check_layer(case["layers"][0], mode, 4) == 16 * 16 * (channels // 256) * (
        outputs // 128
    )
    assert check_row_trace(tmp_path / "report.json", case) == 16 * 16 * (
        channels // 256
    )
    steps = case["layers"][0]["work"]["padded_vector_correction_steps"]
    assert steps == 0 if mode == "normalized8" else steps > 0


@pytest.mark.parametrize(
    "key",
    (
        "fp32_normalization_products",
        "integer_query_values",
        "reciprocal_values",
        "actual_carrier_container_bytes",
        "source_header_logical_bytes",
        "source_sparse_count_and_entry_bytes",
        "rhs_row_read_bytes",
    ),
)
def test_audit_rejects_an_omitted_frontend_or_correction_cost(tmp_path, key):
    case = actual_case(tmp_path, "normalized9-s4")
    bad = deepcopy(case["layers"][0])
    assert bad["work"][key] > 0
    bad["work"][key] -= 1
    with pytest.raises(AssertionError):
        check_layer(bad, case["mode"], 4)


def test_fixed8_cannot_report_adaptive_decisions(tmp_path):
    case = actual_case(tmp_path, "normalized9-s8")
    case["mode"] = "normalized8"
    with pytest.raises(AssertionError):
        check_row_trace(tmp_path / "report.json", case)


def test_audit_rejects_relabelled_frontend_identity(tmp_path):
    case = actual_case(tmp_path, "normalized9-s4")
    case["layers"][0]["source_batches"][0]["stripes"][0]["reciprocals"]["dtype"] = "<f8"
    with pytest.raises(AssertionError):
        check_layer(case["layers"][0], case["mode"], 4)
