"""Exercise the complete profile writer with real update and inverse schedulers."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from array_evidence_audit import digest
from complex_winograd import ORBITS
import profile_column_inverse_service as profile
from joint_column_storage import JointColumnContract


@pytest.mark.parametrize(
    "plan_mode", ["unplanned", "matched", "wrong-engines", "no-contract"]
)
@pytest.mark.parametrize("layout", ["karatsuba", "packed-components-v1"])
def test_profile_keeps_source_provenance_and_charges_fixed_register_lanes(
    tmp_path, monkeypatch, plan_mode, layout
):
    source = tmp_path / "source.json"
    source.write_text(json.dumps(dict(status="complete")))
    groups = (
        tuple(
            tuple(
                (True,)
                for _ in range(
                    1
                    if pair == (i, j)
                    else 2
                    if layout == "packed-components-v1"
                    else 3
                )
            )
            for i, j, pair in ORBITS
        ),
    )
    selected = dict(
        layer="one",
        batch_start=0,
        panel_start=0,
        rows=1,
        outputs=7,
        array_vectors=36 if layout == "packed-components-v1" else 46,
        logical_packets=36 if layout == "packed-components-v1" else 46,
        groups=groups,
        service_layout=layout,
        karatsuba_sign=-1,
    )
    if plan_mode != "unplanned":
        selected["cohort_plan"] = JointColumnContract(
            row_engines=1 if plan_mode == "wrong-engines" else 4
        ).plan(channels=32, outputs=7, regions=1)
    monkeypatch.setattr(profile, "ROOT", tmp_path)
    monkeypatch.setattr(
        profile,
        "source_provenance",
        lambda *args: dict(source_sha256={"source.py": "pinned"}),
    )
    monkeypatch.setattr(profile, "audit", lambda path: dict(status="tested-separately"))
    monkeypatch.setattr(profile, "select", lambda *args, **kwargs: [selected])
    out = tmp_path / "results/service"
    arguments = ["profile", "--source", str(source), "--output", str(out)]
    if plan_mode in ("matched", "wrong-engines"):
        arguments += ["--contract", "four-rows-four-arithmetic"]
    monkeypatch.setattr(sys, "argv", arguments)
    if plan_mode in ("wrong-engines", "no-contract"):
        with pytest.raises(ValueError if plan_mode == "wrong-engines" else SystemExit):
            profile.main()
        assert not out.exists()
        return
    profile.main()
    result = json.loads((out / "report.json").read_text())
    assert result["source_sha256"] == {"source.py": "pinned"}
    assert result["source_report_sha256"] == digest(source)
    contracts = result["witnesses"][0]["contracts"]
    assert len(contracts) == (1 if plan_mode == "matched" else 6)
    for row in contracts:
        assert row["fixed_return_vectors"] == selected["array_vectors"]
        assert (
            row["allocated_inverse_register_capacity_bytes"]
            == 4096 * row["inverse_contract"]["engines"]
        )
        assert row["spatial_valid_read_bytes"] == 40 * 7 * 4
        assert row["spatial_valid_write_bytes"] == 56 * 7 * 4
        assert (
            row["strict_phase_witness_slots"]
            == row["initialization_slots"]
            + row["coordinate_update_slots"]
            + row["inverse_slots"]
        )
