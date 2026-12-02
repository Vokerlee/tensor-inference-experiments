"""The independent integer auditor must reject source, descriptor and cost edits."""

import copy
from pathlib import Path
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from block_scale_formats import encode
from integer_observer_audit import audit_record
from probe_integer_observer_gating import probe
from test_paired_integer_observer import fixture


def evidence(format):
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
    arrays, row = probe(inp, model, format)
    return inp, model, arrays, {"format": format, **row}


@pytest.mark.parametrize(
    "format", ["int8-r12", "int8-r16", "int12-r12", "ipot8-r12", "ipot12-r12"]
)
def test_independent_states_bounds_and_counts_match_all_formats(format):
    result = audit_record(*evidence(format))
    assert result["active_groups"] == 1 and result["zero_groups"] == 5


@pytest.mark.parametrize(
    "field",
    [
        "nonzero_groups",
        "projection_codes",
        "fractional_residual",
        "projection_accumulator",
        "first_components",
    ],
)
def test_corrupt_integer_evidence_is_rejected(field):
    inp, model, arrays, row = evidence("ipot8-r12")
    changed = copy.deepcopy(arrays)
    changed[field].flat[0] += 1
    with pytest.raises(ValueError):
        audit_record(inp, model, changed, row)


def test_omitted_gather_cost_and_nonfinite_energy_are_rejected():
    inp, model, arrays, row = evidence("ipot8-r12")
    changed = copy.deepcopy(row)
    changed["gated_work"]["observer_gathered_source_code_values"] = 0
    with pytest.raises(ValueError, match="gated observer work"):
        audit_record(inp, model, arrays, changed)
    arrays["energy"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        audit_record(inp, model, arrays, row)


def test_auditor_imports_without_torch_or_producer_modules():
    code = "import sys;sys.path.insert(0,sys.argv[1]);import report_integer_observer_gating;assert 'torch' not in sys.modules"
    subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(Path(__file__).resolve().parents[1] / "scripts"),
        ],
        check=True,
    )
