"""Independent artifact/weight checks, not a second hidden-activation replay."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import time

import numpy as np
from safetensors import safe_open

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")


def historical_sources(root, report):
    """Verify recorded source blobs without requiring today's checkout to match."""
    revision = report["experiments"]["commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("a full immutable producer revision is required")
    for name, expected in report["source_sha256"].items():
        if Path(name).name != name or not name.endswith(".py"):
            raise ValueError("direct Python source filenames required")
        blob = subprocess.check_output(
            ["git", "show", f"{revision}:scripts/{name}"], cwd=root
        )
        assert hashlib.sha256(blob).hexdigest() == expected


def check_metrics(values, labels, reference, recorded):
    predicted = values.argmax(axis=1)
    assert recorded["samples"] == len(labels)
    assert recorded["predictions"] == predicted.tolist()
    assert recorded["top1_correct"] == int((predicted == labels).sum())
    assert recorded["top1_reference_agreement"] == int(
        (predicted == reference.argmax(axis=1)).sum()
    )
    delta = values.astype(np.float64) - reference.astype(np.float64)
    squared = np.square(delta).sum()
    expected = dict(
        logit_rmse=np.sqrt(squared / delta.size),
        logit_relative_l2=np.sqrt(
            squared / np.square(reference.astype(np.float64)).sum()
        ),
    )
    for key, value in expected.items():
        np.testing.assert_allclose(value, recorded[key], rtol=2e-12, atol=1e-14)


def check_weights(report):
    checkpoint = report["checkpoint"]
    directory = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + checkpoint["repository"].replace("/", "--"))
        / "snapshots"
        / checkpoint["revision"]
    )
    for name, expected in checkpoint["files_sha256"].items():
        assert digest(directory / name) == expected
    count = 0
    with safe_open(directory / "model.safetensors", framework="np") as tensors:
        for name, record in report["settings"]["weight_bank"].items():
            original = tensors.get_tensor(name + ".weight")
            assert array_identity(original) == record["original"]
            n, k = original.shape
            blocks = np.pad(original, ((0, 0), (0, (-k) % 256))).reshape(n, -1, 256)
            maxima = np.max(np.abs(blocks), axis=-1)
            ideal = np.where(maxima > 0, maxima.astype(np.float64) / 127, 1)
            steps = ideal.astype(np.float32)
            steps = np.where(
                steps.astype(np.float64) < ideal,
                np.nextafter(steps, np.float32(np.inf)),
                steps,
            )
            codes = np.rint(
                np.divide(blocks, steps[..., None], dtype=np.float32)
            ).astype(np.int8)
            restored = (
                (codes.astype(np.float32) * steps[..., None])
                .reshape(n, -1)[:, :k]
                .copy()
            )
            for key, array in [
                ("codes", codes),
                ("steps", steps),
                ("restored", restored),
            ]:
                assert array_identity(array) == record[key]
            count += codes.size
    return count


def check_inventory(case, report):
    records = case["layers"]
    if case["name"] in ("native", "weights8"):
        assert records == case["totals"] == {}
        return 0
    events = {event["layer"]: event for event in report["geometry"]["events"]}
    samples = len(report["dataset"]["manifest"])
    assert set(records) == set(report["settings"]["selected_layers"])
    totals = {}
    for name, row in records.items():
        event = events[name]
        k, n = event["input_shape"][-1], event["output_shape"][-1]
        m = int(np.prod(event["input_shape"][:-1])) * samples
        groups = (k + 255) // 256
        assert row["calls"] == samples
        assert row["source_values"] == row["range_values"] == m * k
        assert row["source_groups"] == m * groups
        assert row["mathematical_macs"] == m * k * n
        assert row["integer_group_products"] == m * groups
        assert row["padded_integer_macs"] == m * groups * 256 * ((n + 127) // 128 * 128)
        assert 0 <= row["fine_groups"] <= row["active_groups"] <= m * groups
        assert (
            row["total_encoder_values"]
            == row["fine_encoder_values"] + row["coarse_encoder_values"]
        )
        lattice = case["name"] in ("lattice-proxy", "lattice-certified")
        assert 0 <= row["total_encoder_values"] <= (3 if lattice else 2) * m * k
        if lattice:
            assert row["total_encoder_values"] == 3 * m * k
            assert row["extra_fine_reference_values"] == m * k
            assert row["direct_pot5_encoder_values"] == m * k
            assert row["selector_integer_residual_subtractions"] == 2 * m * k
            assert row["selector_small_square_lookups"] == 2 * m * k
            assert row["selector_integer_absolute_differences"] == m * k
            assert row["selector_integer_reduction_additions"] == 3 * m * (k - groups)
            assert (
                row["selector_group_comparisons"]
                == row["source_mode_bytes"]
                == m * groups
            )
            assert row["reference_padded_score_values"] == m * groups * 256
            assert row["selected_fp4_groups"] == row["fine_groups"]
            assert (
                row["selected_fp4_groups"] + row["selected_pot5_groups"] == m * groups
            )
        if "shared_source_bit_decodes" in row:
            assert row["shared_source_bit_decodes"] == m * k
            assert row["reference_padded_shared_source_bit_decodes"] == m * groups * 256
            assert row["shared_integer_candidate_values"] == 2 * m * k
            assert row["shared_integer_reference_values"] == m * k
            assert row["shared_integer_microgroup_range_values"] == m * k
            assert row["reference_carrier_container_bytes"] == 2 * m * groups * 256
            assert row["logical_shared_carrier_payload_bytes"] == sum(
                m * ((10 * min(256, k - 256 * g) + 7) // 8) for g in range(groups)
            )
        if case["name"] == "range-fp4-pot5":
            microgroups = m * ((k + 31) // 32)
            assert (
                row["range_format_bit_decodes"] == row["total_encoder_values"] == m * k
            )
            assert row["reference_padded_range_format_bit_decodes"] == m * groups * 256
            assert row["microgroup_range_values"] == m * k
            assert row["microgroup_range_comparisons"] == 2 * microgroups
            assert row["source_threshold_comparisons"] == 3 * row["fine_encoder_values"]
            assert row["integer_pot5_roundings"] == row["coarse_encoder_values"]
            assert (
                row["selected_fp4_microgroups"] + row["selected_pot5_microgroups"]
                == microgroups
            )
            assert (
                0
                <= row["selected_pot5_wide_microgroups"]
                <= row["selected_pot5_microgroups"]
            )
            assert (
                row["reference_padded_fp4_threshold_comparisons"] // 3
                + row["reference_padded_pot5_roundings"]
                == m * groups * 256
            )
            assert row["source_pot_bases"] == m * groups
            mode_bytes = sum(
                m * ((2 * ((min(256, k - 256 * g) + 31) // 32) + 7) // 8)
                for g in range(groups)
            )
            assert row["microgroup_mode_bytes"] == mode_bytes
            headers = 2 * m * groups + mode_bytes
            lower = headers + sum(
                m * ((4 * min(32, k - start) + 7) // 8) for start in range(0, k, 32)
            )
            upper = headers + sum(
                m * ((5 * min(32, k - start) + 7) // 8) for start in range(0, k, 32)
            )
            assert lower <= row["proposed_source_layout_bytes"] <= upper
        assert (
            0
            <= row["diagnostic_nonzero_weight_repair_products"]
            <= row["virtual_sign_product_opportunities"]
        )
        assert (
            row["virtual_sign_product_opportunities"]
            == row["virtual_sign_positions"] * n
        )
        if case["name"].startswith("uniform"):
            bits = int(case["name"][-1])
            direct = sum(
                m * ((bits * min(256, k - 256 * g) + 7) // 8 + 2) for g in range(groups)
            )
            assert row["uniform_direct_source_layout_bytes"] == direct
            assert row["coarse_encoder_values"] == 0
            if bits != 5:
                assert row["proposed_source_layout_bytes"] == direct
        if case["name"] == "linear5":
            assert row["source_fp32_steps"] == m * groups
            assert row["source_step_output_multiplies"] == m * groups * n
            assert row["declared_padded_source_step_multiplies"] == m * groups * (
                (n + 127) // 128 * 128
            )
            assert row["uniform_direct_source_layout_bytes"] == sum(
                m * ((5 * min(256, k - 256 * g) + 7) // 8 + 4) for g in range(groups)
            )
        if case["name"] in ("uniform5", "fixed8", "width16", "linear5"):
            header_bytes = 5 if case["name"] == "linear5" else 3
            base = sum(
                m * ((4 * min(256, k - 256 * g) + 7) // 8 + header_bytes)
                for g in range(groups)
            )
            upper = base + sum(
                m * ((min(256, k - 256 * g) + 7) // 8) for g in range(groups)
            )
            assert base <= row["proposed_source_layout_bytes"] <= upper
        if case["name"] in ("integer-fp4-m10", "integer-fp4-m10-ceil"):
            microgroups = m * ((k + 31) // 32)
            assert row["valid_microgroups"] == microgroups
            assert row["source_pot_bases"] == m * groups
            assert row["total_encoder_values"] == row["decoder_lookups"] == m * k
            assert row["source_threshold_comparisons"] == 3 * m * k
            assert row["reference_padded_threshold_comparisons"] == 3 * m * groups * 256
            assert row["microfactor_comparisons"] == 4 * microgroups
            assert row["reference_padded_microfactor_comparisons"] == 32 * m * groups
            histogram = [row[f"microfactor_{factor}_groups"] for factor in range(1, 11)]
            assert all(value >= 0 for value in histogram)
            assert sum(histogram) == microgroups
            assert 0 <= row["zero_microgroups"] <= microgroups
            assert (
                0 <= row["diagnostic_microgroups_with_clipped_extrema"] <= microgroups
            )
            if case["name"].endswith("-ceil"):
                assert row["diagnostic_microgroups_with_clipped_extrema"] == 0
            assert row["proposed_source_layout_bytes"] == sum(
                m * ((4 * length + 7) // 8 + (4 * ((length + 31) // 32) + 7) // 8 + 2)
                for length in (min(256, k - 256 * g) for g in range(groups))
            )
        for key, value in row.items():
            totals[key] = totals.get(key, 0) + value
    assert totals == case["totals"]
    return len(records) * samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    reports, arrays, checked = [], [], []
    for directory in args.campaign:
        path = directory / "report.json"
        report = json.loads(path.read_text())
        assert report["status"] == "complete" and report["native_repeat_identical"]
        historical_sources(ROOT, report)
        artifact = ROOT / report["arrays"]
        assert digest(artifact) == report["arrays_sha256"]
        with np.load(artifact, allow_pickle=False) as stored:
            data = {key: stored[key].copy() for key in stored.files}
        labels = np.array(
            [item["target"] for item in report["dataset"]["manifest"]], np.int64
        )
        np.testing.assert_array_equal(labels, data["labels"])
        for case in report["cases"]:
            values = data[case["name"]]
            assert values.shape == (len(labels), 1000) and np.isfinite(values).all()
            assert array_identity(values) == case["output_identity"]
            check_metrics(values, labels, data["native"], case["metrics"])
        calls = sum(check_inventory(case, report) for case in report["cases"])
        checked.append(
            dict(
                campaign=str(directory),
                report_sha256=digest(path),
                weight_codes_checked=check_weights(report),
                selected_calls_checked=calls,
                passed=True,
            )
        )
        reports.append(report)
        arrays.append(data)
    comparisons = []
    for j in range(1, len(reports)):
        first, later = reports[0], reports[j]
        assert first["checkpoint"] == later["checkpoint"]
        assert first["settings"] == later["settings"]
        lookup = {
            item["processed_identity"]["sha256"]: i
            for i, item in enumerate(later["dataset"]["manifest"])
        }
        common = 0
        for i, item in enumerate(first["dataset"]["manifest"]):
            other = lookup.get(item["processed_identity"]["sha256"])
            if other is None:
                continue
            assert item == later["dataset"]["manifest"][other]
            for case in first["cases"]:
                np.testing.assert_array_equal(
                    arrays[0][case["name"]][i], arrays[j][case["name"]][other]
                )
            common += 1
        comparisons.append(
            dict(
                first=checked[0]["campaign"],
                later=checked[j]["campaign"],
                shared_inputs=common,
                identical_logit_values=common * len(first["cases"]) * 1000,
            )
        )
    result = dict(
        status="complete",
        **provenance,
        campaigns=checked,
        comparisons=comparisons,
        limitations=[
            "Independent metrics, artifact hashes, static geometry/counter consistency and W8 reconstruction. Does NOT independently reconstruct hidden activations, selected masks or every receiving output; algorithm/integer tests cover separate small oracles.",
            "Shared-input matching checks deterministic replay across campaign orders, not independent samples or population accuracy. Layout counts remain unsynthesized inventories, not packets or energy.",
        ],
        elapsed_seconds=time.monotonic() - started,
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
