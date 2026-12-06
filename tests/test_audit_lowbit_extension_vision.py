from pathlib import Path
import sys
import hashlib
import subprocess

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_lowbit_extension_vision import (
    check_inventory,
    check_metrics,
    historical_sources,
)


@pytest.mark.parametrize(
    "field", ["microgroup_range_comparisons", "microgroup_mode_bytes"]
)
def test_range_format_audit_rejects_missing_range_work_or_modes(field):
    import torch
    from cpu_int8_matrix import prepare_weights
    from lowbit_extension_torch import linear
    from range_format_source import POLICY, encode

    source = torch.arange(780, dtype=torch.float32).reshape(2, 390) / 17
    codes = np.ones((5, 2, 256), np.int8)
    codes[:, 1, 134:] = 0
    bank = prepare_weights(codes, np.ones((5, 2), np.float32))
    _, counts = linear(source, bank, None, POLICY, encoder=encode)
    row = dict(calls=1, **counts)
    case = dict(name=POLICY, layers={"layer": row}, totals=dict(row))
    report = dict(
        dataset=dict(manifest=[{}]),
        settings=dict(selected_layers=["layer"]),
        geometry=dict(
            events=[
                dict(layer="layer", input_shape=[1, 2, 390], output_shape=[1, 2, 5])
            ]
        ),
    )
    assert check_inventory(case, report) == 1
    row[field] += 1
    case["totals"] = dict(row)
    with pytest.raises(AssertionError):
        check_inventory(case, report)


@pytest.mark.parametrize(
    "field", ["shared_source_bit_decodes", "logical_shared_carrier_payload_bytes"]
)
def test_shared_front_inventory_rejects_forged_source_work_and_carrier_bytes(field):
    import torch
    from cpu_int8_matrix import prepare_weights
    from lowbit_extension_torch import linear
    from shared_lattice_selection import encode

    source = torch.arange(780, dtype=torch.float32).reshape(2, 390) / 17
    codes = np.ones((5, 2, 256), np.int8)
    codes[:, 1, 134:] = 0
    bank = prepare_weights(codes, np.ones((5, 2), np.float32))
    _, counts = linear(source, bank, None, "lattice-proxy", encoder=encode)
    row = dict(calls=1, **counts)
    case = dict(name="lattice-proxy", layers={"layer": row}, totals=dict(row))
    report = dict(
        dataset=dict(manifest=[{}]),
        settings=dict(selected_layers=["layer"]),
        geometry=dict(
            events=[
                dict(layer="layer", input_shape=[1, 2, 390], output_shape=[1, 2, 5])
            ]
        ),
    )
    assert check_inventory(case, report) == 1
    row[field] += 1
    case["totals"] = dict(row)
    with pytest.raises(AssertionError):
        check_inventory(case, report)


def test_historical_source_verification_survives_a_later_checkout_edit(tmp_path):
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    source = scripts / "producer.py"
    original = b"value = 1\n"
    source.write_bytes(original)
    subprocess.run(["git", "add", "scripts/producer.py"], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "original",
        ],
        cwd=tmp_path,
        check=True,
    )
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True
    ).strip()
    report = dict(
        experiments=dict(commit=revision),
        source_sha256={"producer.py": hashlib.sha256(original).hexdigest()},
    )
    source.write_text("value = 2\n")
    historical_sources(tmp_path, report)
    report["source_sha256"]["producer.py"] = "0" * 64
    with pytest.raises(AssertionError):
        historical_sources(tmp_path, report)


def test_changed_predictions_cannot_be_hidden_by_a_forged_agreement_count():
    reference = np.array([[3, 1], [1, 3]], np.float32)
    values = reference[:, ::-1].copy()
    recorded = dict(
        samples=2,
        predictions=[1, 0],
        top1_correct=0,
        top1_reference_agreement=0,
        logit_rmse=2,
        logit_relative_l2=np.sqrt(0.8),
    )
    check_metrics(values, np.array([0, 1]), reference, recorded)
    with pytest.raises(AssertionError):
        check_metrics(
            values,
            np.array([0, 1]),
            reference,
            dict(recorded, top1_reference_agreement=2),
        )


def test_inventory_rejects_an_uncharged_padded_integer_output_width():
    row = dict(
        calls=3,
        source_values=6 * 256,
        range_values=6 * 256,
        source_groups=6,
        active_groups=6,
        fine_groups=2,
        mathematical_macs=6 * 256 * 5,
        integer_group_products=6,
        padded_integer_macs=6 * 256 * 128,
        total_encoder_values=2560,
        fine_encoder_values=1536,
        coarse_encoder_values=1024,
        virtual_sign_positions=2,
        virtual_sign_product_opportunities=10,
        diagnostic_nonzero_weight_repair_products=8,
        proposed_source_layout_bytes=788,
    )
    case = dict(name="fixed8", layers={"layer": row}, totals=dict(row))
    report = dict(
        dataset=dict(manifest=[{}, {}, {}]),
        settings=dict(selected_layers=["layer"]),
        geometry=dict(
            events=[
                dict(layer="layer", input_shape=[1, 2, 256], output_shape=[1, 2, 5])
            ]
        ),
    )
    assert check_inventory(case, report) == 3
    case["layers"]["layer"]["padded_integer_macs"] = 6 * 256 * 5
    with pytest.raises(AssertionError):
        check_inventory(case, report)


@pytest.mark.parametrize("corruption", ["factor_histogram", "tail_padding", "clipping"])
def test_microfactor_inventory_rejects_forged_histograms_padding_and_containment(
    corruption,
):
    # Two source rows, K=390: 26 valid G32 blocks, 32 padded blocks.
    row = dict(
        calls=1,
        source_values=780,
        range_values=780,
        source_groups=4,
        active_groups=4,
        fine_groups=4,
        mathematical_macs=3900,
        integer_group_products=4,
        padded_integer_macs=4 * 256 * 128,
        fine_encoder_values=780,
        coarse_encoder_values=0,
        total_encoder_values=780,
        virtual_sign_positions=0,
        virtual_sign_product_opportunities=0,
        diagnostic_nonzero_weight_repair_products=0,
        valid_microgroups=26,
        source_pot_bases=4,
        decoder_lookups=780,
        source_threshold_comparisons=2340,
        reference_padded_threshold_comparisons=3072,
        microfactor_comparisons=104,
        reference_padded_microfactor_comparisons=128,
        zero_microgroups=1,
        diagnostic_microgroups_with_clipped_extrema=0,
        proposed_source_layout_bytes=2 * (128 + 4 + 2 + 67 + 3 + 2),
        **{
            f"microfactor_{factor}_groups": 26 if factor == 1 else 0
            for factor in range(1, 11)
        },
    )
    case = dict(name="integer-fp4-m10-ceil", layers={"layer": row}, totals=dict(row))
    report = dict(
        dataset=dict(manifest=[{}]),
        settings=dict(selected_layers=["layer"]),
        geometry=dict(
            events=[
                dict(layer="layer", input_shape=[1, 2, 390], output_shape=[1, 2, 5])
            ]
        ),
    )
    assert check_inventory(case, report) == 1
    key, value = {
        "factor_histogram": ("microfactor_1_groups", 25),
        "tail_padding": ("valid_microgroups", 32),
        "clipping": ("diagnostic_microgroups_with_clipped_extrema", 1),
    }[corruption]
    row[key] = value
    case["totals"] = dict(row)
    with pytest.raises(AssertionError):
        check_inventory(case, report)
