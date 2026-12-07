"""Real C/N-asymmetric convolutions exercise generalized row/accounting audits."""

from pathlib import Path
import numpy as np
import pytest
import torch

from audit_cpu_sana_post_controls import check_layer, check_row_trace
from audit_range_carry_rows import check_case as check_range_case
from cpu_sana_quantization import convolution
from post_control_rows import Recorder
from range_carry_batch_receiver import ROW_FIELDS


@pytest.mark.parametrize("channels,outputs", ((256, 256), (256, 512), (512, 256)))
@pytest.mark.parametrize(
    "mode",
    ("raw-post8", "zero-point8", "adaptive9-s4", "adaptive9-s8", "range-carry-s4-g1"),
)
def test_actual_complete_convolution_geometry_and_row_audits(
    tmp_path, channels, outputs, mode
):
    torch.set_num_threads(2)
    rng = np.random.default_rng(channels + outputs)
    data = rng.normal(size=(1, channels, 8, 8)).astype(np.float32)
    data[:, 0] *= 30  # Exercise accepted sparse refinements, not just coarse fallbacks.
    values = torch.from_numpy(data).bfloat16()
    weights = rng.normal(size=(outputs, channels, 3, 3)).astype(np.float32)
    recorder = Recorder(fields=ROW_FIELDS if mode.startswith("range-") else None)
    sources = []
    _, work = convolution(
        values,
        weights,
        mode=mode,
        regions_per_batch=4,
        source_records=sources,
        post_trace=(
            None
            if mode in ("raw-post8", "zero-point8")
            else lambda loc, rows: recorder.add("conv", loc, rows)
        ),
    )
    layer = dict(
        layer="conv",
        input_shape=[1, channels, 8, 8],
        output_shape=[1, outputs, 8, 8],
        source_mode=mode,
        work=work,
        source_batches=sources,
    )
    expected = 16 * 4 * 4 * (channels // 256) * (outputs // 128)
    if mode.startswith("range-"):
        trace = recorder.save(tmp_path / "rows.npz", ["conv"])
        checked = check_range_case(
            tmp_path / "report.json",
            dict(mode=mode, row_trace=trace, layers=[layer]),
            4,
        )
        assert checked["logical_rows_checked"] == expected
        assert checked["source_trace_rows_checked"] == 16 * 4 * 4 * (channels // 256)
        assert work["padded_vector_correction_steps"] > 0
    else:
        assert check_layer(layer, mode, 4) == expected
        if mode.startswith("adaptive9-"):
            trace = recorder.save(tmp_path / "rows.npz", ["conv"])
            assert check_row_trace(
                tmp_path / "report.json",
                dict(mode=mode, row_trace=trace, layers=[layer]),
            ) == 16 * 4 * 4 * (channels // 256)
            assert work["padded_vector_correction_steps"] > 0


def test_geometry_audit_rejects_a_misreported_output_panel_count(tmp_path):
    rng = np.random.default_rng(328)
    values = torch.from_numpy(
        rng.normal(size=(1, 256, 4, 4)).astype(np.float32)
    ).bfloat16()
    weights = rng.normal(size=(256, 256, 3, 3)).astype(np.float32)
    source = []
    _, work = convolution(values, weights, mode="zero-point8", source_records=source)
    layer = dict(
        layer="conv",
        input_shape=[1, 256, 4, 4],
        output_shape=[1, 512, 4, 4],
        source_mode="zero-point8",
        work=work,
        source_batches=source,
    )
    with pytest.raises(AssertionError):
        check_layer(layer, "zero-point8", 4)
