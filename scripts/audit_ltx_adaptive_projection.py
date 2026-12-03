#!/usr/bin/env python3
"""Audit complete LTX precision-control evidence using NumPy and the stdlib.

Recompute saved policy decisions, disjoint work, coordinate seeds, trajectory
and decoded-frame metrics. Native network execution, observed bounds, actual
receiving outputs and PRNG independence are inherited, not re-executed here.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from array_evidence_audit import digest
from campaign_source_audit import verify_source
from rms_norm_audit import FORWARD_SHA256, recorded_budget

ROOT = Path(__file__).resolve().parents[1]
COUNTERS = (
    "low_windows",
    "total_windows",
    "receiving_products",
    "receiving_macs",
    "generated_rng_values",
    "useful_rng_source_values",
    "baseline_k128_partial_vectors",
    "proposed_k256_or_k128_partial_vectors",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_file(directory, name, sha):
    relative = Path(name)
    require(
        not relative.is_absolute() and ".." not in relative.parts,
        "unsafe evidence path",
    )
    path = directory / relative
    require(digest(path) == sha, "preserved evidence file changed")
    return path


def arrays(directory, entry):
    path = checked_file(directory, entry["arrays"], entry["arrays_sha256"])
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def metrics(actual, reference, *, latent=False):
    require(actual.shape == reference.shape, "paired output shape mismatch")
    require(
        np.isfinite(actual).all() and np.isfinite(reference).all(),
        "nonfinite paired output",
    )
    delta = actual.astype(np.float64).ravel() - reference.astype(np.float64).ravel()
    reference = np.asarray(reference)
    mse = float(np.dot(delta, delta) / delta.size)
    ref = reference.astype(np.float64).ravel()
    energy = float(np.dot(ref, ref) / ref.size)
    result = {
        "rmse": math.sqrt(mse),
        "mean_error": float(np.sum(delta) / delta.size),
        "maximum_absolute_error": float(np.max(np.abs(delta))),
        "relative_mse": mse / energy if energy else None,
        "identical": bool(np.array_equal(actual, reference)),
    }
    if latent:
        result["identical_bytes"] = (
            actual.dtype == reference.dtype and actual.tobytes() == reference.tobytes()
        )
    else:
        result["psnr_unit_range"] = -10 * math.log10(mse) if mse else None
    return result


def compare_fields(actual, recorded):
    for key, value in actual.items():
        expected = recorded[key]
        if value is None or isinstance(value, bool):
            valid = value == expected
        else:
            valid = expected is not None and math.isclose(
                value, expected, rel_tol=1e-10, abs_tol=1e-12
            )
        require(valid, f"recorded metric/counter differs: {key}")


def audit_call(entry, tensors, settings):
    """Derive all receiving counters from shapes and preserved selection masks."""
    shape, output = entry["input_shape"], entry["output_shape"]
    require(
        len(shape) >= 2 and shape[:-1] == output[:-1], "projection batch shapes differ"
    )
    require(
        all(isinstance(x, int) and x > 0 for x in shape + output),
        "invalid projection shape",
    )
    m, k, n = math.prod(shape[:-1]), shape[-1], output[-1]
    statistic_source = settings.get("residual_statistics", "recomputed")
    require(
        statistic_source in ("recomputed", "producer-rms"),
        "unknown residual-statistic source",
    )
    require(
        entry.get("residual_statistics", statistic_source) == statistic_source,
        "residual-statistic source differs",
    )
    producer = None
    if statistic_source == "producer-rms":
        require(
            settings.get("versioned_activation_tensors") is True
            and settings.get("rms_forward_sha256") == FORWARD_SHA256
            and entry["mode"] in ("panel-a16", "adaptive-a8")
            and settings.get("selection_granularity") == "row-bound",
            "producer RMS mode lacks its versioned whole-row contract",
        )
        producer = recorded_budget(entry, tensors, m, n)
    else:
        require(
            not any(name.startswith("rms_") for name in tensors),
            "unexpected producer RMS evidence",
        )
    activation_format = entry.get(
        "activation_format",
        "bf16" if entry["mode"] in ("monolithic-a16", "panel-a16") else "int8",
    )
    require(activation_format in ("bf16", "int8", "fp8-e4m3"), "unknown source format")
    require(
        activation_format == settings.get("activation_format", activation_format),
        "source format differs from the case settings",
    )
    scale_format = settings.get("activation_scale_format", "pot")
    require(
        scale_format in ("pot", "dyadic3", "linear")
        and entry.get("activation_scale_format", scale_format) == scale_format,
        "source scale format differs from the declared case",
    )
    if scale_format != "pot":
        require(
            activation_format == "int8"
            and entry["mode"] == "uniform-a8"
            and entry["rounding"] == "rne",
            "general source scales require uniform INT8 nearest-even encoding",
        )
    if activation_format == "fp8-e4m3":
        require(
            entry["mode"] == "uniform-a8"
            and entry["rounding"] == "rne"
            and settings.get("activation_format") == activation_format,
            "FP8 source control must use uniform nearest-even encoding",
        )
    panels = (n + 127) // 128
    baseline = m * panels * ((k + 127) // 128)
    counters = dict.fromkeys(COUNTERS, 0)
    counters.update(
        total_windows=m * panels,
        receiving_macs=m * k * n,
        baseline_k128_partial_vectors=baseline,
    )
    inventory = {
        "rows": m,
        "any_low_rows": 0,
        "all_low_rows": 0,
        "mixed_rows": 0,
        "bf16_source_bytes": 2 * m * k,
        "dual_source_code_bytes": 2 * m * k,
    }
    if entry["mode"] == "monolithic-a16":
        require(
            not tensors, "monolithic case unexpectedly preserved a selection policy"
        )
        counters.update(
            receiving_products=1, proposed_k256_or_k128_partial_vectors=baseline
        )
    else:
        selected = tensors["selected"]
        require(
            selected.dtype == np.bool_ and selected.shape == (m, panels),
            "invalid saved mask",
        )
        require(
            tensors["gate"].shape == (n,) and np.isfinite(tensors["gate"]).all(),
            "invalid gate",
        )
        mode = entry["mode"]
        require(
            mode in ("panel-a16", "uniform-a8", "adaptive-a8"), "unknown receiving mode"
        )
        if mode == "panel-a16":
            require(not selected.any(), "A16 control contains A8 windows")
        else:
            require(
                tensors["scales"].shape == (m, (k + 255) // 256),
                "source scale shape mismatch",
            )
            scales = tensors["scales"]
            require(
                np.isfinite(scales).all() and (scales > 0).all(),
                "invalid source scales",
            )
            if scale_format != "pot":
                require(
                    scales.dtype == np.float32
                    and (scales >= np.finfo(np.float32).tiny).all(),
                    "general source grids require normal FP32 scales",
                )
            if scale_format == "pot":
                require(
                    (np.frexp(scales)[0] == 0.5).all(), "non power-of-two source grid"
                )
            elif scale_format == "dyadic3":
                mantissa = np.frexp(scales)[0] * 16
                require(
                    (mantissa == np.floor(mantissa)).all(),
                    "invalid dyadic3 source grid",
                )
            require(
                tensors["active"].shape == scales.shape
                and tensors["active"].dtype == np.bool_,
                "invalid source activity",
            )
            if mode == "uniform-a8":
                require(selected.all(), "uniform A8 control contains fallback windows")
            else:
                granularity = entry.get("selection_granularity", "panel")
                require(
                    granularity == settings.get("selection_granularity", "panel"),
                    "selection granularity differs",
                )
                require(
                    granularity in ("panel", "row", "row-bound"),
                    "unknown selection granularity",
                )
                bound, residual = (
                    tensors["bound_squared"],
                    tensors["residual_panel_squared"],
                )
                require(
                    bound.shape
                    == residual.shape
                    == ((m, 1) if granularity == "row-bound" else selected.shape),
                    "risk array shape mismatch",
                )
                require(
                    np.isfinite(bound).all()
                    and np.isfinite(residual).all()
                    and (bound >= 0).all()
                    and (residual >= 0).all(),
                    "invalid risk arrays",
                )
                expected = bound <= settings["local_tolerance"] ** 2 * residual
                if producer is not None:
                    lower, valid = producer
                    require(
                        granularity == "row-bound"
                        and np.array_equal(residual[:, 0], lower.astype(np.float64)),
                        "policy did not use the recorded producer lower budget",
                    )
                    expected &= valid[:, None]
                if granularity == "row-bound":
                    expected = np.repeat(expected, panels, axis=1)
                if granularity == "row":
                    expected = np.repeat(expected.all(axis=1)[:, None], panels, axis=1)
                require(
                    np.array_equal(selected, expected), "saved risk decision differs"
                )
        batch = entry["row_batch"]
        layout = entry.get("receiving_layout", "panels")
        require(
            layout in ("panels", "row-wide")
            and layout == settings.get("receiving_layout", "panels"),
            "receiving execution layout differs",
        )
        if layout == "row-wide":
            require(
                mode != "adaptive-a8"
                or entry.get("selection_granularity", "panel") in ("row", "row-bound"),
                "wide receiving layout has panel-dependent precision",
            )
            require(
                (selected == selected[:, :1]).all(),
                "wide receiving mask is not uniform across a row",
            )
        require(isinstance(batch, int) and batch > 0, "invalid row batch")
        seeds = tensors["batch_seeds"]
        require(
            seeds.dtype == np.int64 and seeds.shape == ((m + batch - 1) // batch,),
            "invalid batch seeds",
        )
        any_low, all_low = selected.any(axis=1), selected.all(axis=1)
        for index, start in enumerate(range(0, m, batch)):
            part = selected[start : start + batch]
            for panel in part[:, :1].T if layout == "row-wide" else part.T:
                counters["receiving_products"] += int(panel.any()) + int((~panel).any())
            used = part.any(axis=1)
            expected_seed = -1
            if entry["rounding"] == "sr16" and used.any():
                payload = f'{settings["activation_seed"]}:{entry["step"]}:{entry["name"]}:{start}'.encode()
                expected_seed = int.from_bytes(
                    hashlib.sha256(payload).digest()[:8], "little"
                ) & ((1 << 63) - 1)
                counters["generated_rng_values"] += len(part) * ((k + 255) // 256) * 256
                counters["useful_rng_source_values"] += int(used.sum()) * k
            require(
                int(seeds[index]) == expected_seed,
                "activation RNG coordinate seed differs",
            )
        low = int(selected.sum())
        counters.update(
            low_windows=low,
            proposed_k256_or_k128_partial_vectors=low * ((k + 255) // 256)
            + (m * panels - low) * ((k + 127) // 128),
        )
        inventory.update(
            any_low_rows=int(any_low.sum()),
            all_low_rows=int(all_low.sum()),
            mixed_rows=int((any_low & ~all_low).sum()),
            dual_source_code_bytes=(2 * int((~all_low).sum()) + int(any_low.sum())) * k,
        )
        compare_fields(
            {
                "rows_with_any_low_panel": int(any_low.sum()),
                "rows_with_all_low_panels": int(all_low.sum()),
            },
            entry,
        )
    if "materialized_source_gather_values" in entry:
        mode = entry["mode"]
        shared = (
            mode != "adaptive-a8"
            or entry.get("selection_granularity", "panel") != "panel"
        )
        policy = (
            "none"
            if mode == "monolithic-a16"
            else "shared-row-fanout" if shared else "per-panel"
        )
        require(
            entry["source_gather_policy"] == policy, "source gathering policy differs"
        )
        counters["materialized_source_gather_values"] = (
            0 if mode == "monolithic-a16" else m * k * (1 if shared else panels)
        )
    if "residual_statistics" in settings:
        counters.update(
            residual_norm_read_values=(
                m * n
                if statistic_source == "recomputed" and entry["mode"] == "adaptive-a8"
                else 0
            ),
            producer_statistic_rows=m if producer is not None else 0,
            producer_domain_values_checked=m * n if producer is not None else 0,
        )
    compare_fields(counters, entry)
    return counters, inventory


def complete_report(directory):
    report = json.loads((directory / "report.json").read_text())
    require(report["status"] == "complete", "complete evidence required")
    return report


def audit_case(directory, capture_directory, references):
    report = complete_report(directory)
    capture = complete_report(capture_directory)
    require(
        report["capture_report_sha256"] == digest(capture_directory / "report.json"),
        "native capture link differs",
    )
    verify_source(report, ROOT)
    if report["settings"].get("residual_statistics") == "producer-rms":
        require(
            report["case"] in ("w8-panel-a16", "w8-adaptive")
            and "weight_baseline" in references,
            "producer RMS case lacks a paired weight control",
        )
        require(
            "weight_baseline_frame_bytes_match" in report,
            "producer RMS case lacks a frame byte comparison",
        )
        if report["case"] == "w8-panel-a16":
            require(
                report.get("producer_a16_matches_weight_baseline_bytes") is True,
                "producer A16 byte control was not verified",
            )
    require(
        set(references) == set(report["reference_report_sha256"]),
        "supply every paired reference",
    )
    for label, (path, reference) in references.items():
        require(
            report["settings"].get("vae_execution", {"mode": "untiled"})
            == reference["settings"].get("vae_execution", {"mode": "untiled"}),
            "paired VAE execution settings differ",
        )
        require(
            report["reference_report_sha256"][label] == digest(path / "report.json"),
            "paired report changed",
        )
        require(
            reference["capture_report_sha256"] == report["capture_report_sha256"],
            "paired native capture differs",
        )
        require(
            reference["case"]
            == (
                "original"
                if label == "native"
                else (
                    "fp8-a16"
                    if report["settings"].get("weight_format") == "fp8-e4m3"
                    else "w8-a16"
                )
            ),
            "wrong paired control",
        )
    require(
        capture["native_repeat_matches_bytes"], "native repeat was not byte-checked"
    )
    expected_names = {
        r["checkpoint_key"].removesuffix(".weight") for r in capture["weights"]
    }
    require(
        len(expected_names) == 2 * capture["block_count"],
        "incomplete native target inventory",
    )
    steps = capture["settings"]["steps"]
    require(
        len(report["steps"]) == steps
        and len(report["calls"]) == steps * len(expected_names),
        "incomplete generation",
    )
    totals, inventory = dict.fromkeys(COUNTERS, 0), {}
    for step in range(steps):
        calls = [r for r in report["calls"] if r["step"] == step]
        require(
            len(calls) == len(expected_names)
            and {r["name"] for r in calls} == expected_names,
            "target invocation inventory differs",
        )
        for entry in calls:
            counters, counts = audit_call(
                entry,
                arrays(directory, entry) if "arrays" in entry else {},
                report["settings"],
            )
            for key, value in counters.items():
                totals[key] = totals.get(key, 0) + value
            for key, value in counts.items():
                inventory[key] = inventory.get(key, 0) + value
    compare_fields(totals, report["totals"])
    native_matches = True
    weight_matches = True
    for index, entry in enumerate(report["steps"]):
        native = capture["capture_steps"][index]
        require(
            entry["step"] == native["step"] == index
            and entry["timestep"] == native["timestep"],
            "trajectory schedule differs",
        )
        value = arrays(directory, entry)["latent"]
        original = arrays(capture_directory, native)["latent"]
        repeated = arrays(capture_directory, capture["repeat_steps"][index])["latent"]
        require(
            original.dtype == repeated.dtype
            and original.shape == repeated.shape
            and original.tobytes() == repeated.tobytes(),
            "native repeated trajectory bytes differ",
        )
        current = metrics(value, original, latent=True)
        compare_fields(current, entry["latent_metrics_vs_native"])
        native_matches &= current["identical_bytes"]
        for label, (path, reference) in references.items():
            other = arrays(path, reference["steps"][index])["latent"]
            comparison = metrics(value, other, latent=True)
            compare_fields(
                comparison,
                entry["latent_metrics_vs_" + label + "_case"],
            )
            if label == "weight_baseline":
                weight_matches &= comparison["identical_bytes"]
    require(
        native_matches == report["all_native_steps_match_bytes"],
        "native byte-match summary differs",
    )
    require(
        report["case"] != "original" or native_matches,
        "original control differs from native",
    )
    path = checked_file(directory, report["frames"], report["frames_sha256"])
    with np.load(path, allow_pickle=False) as archive:
        frames = archive["frames"]
    require(
        list(frames.shape) == report["frame_shape"]
        and np.isfinite(frames).all()
        and frames.min() >= 0
        and frames.max() <= 1,
        "invalid decoded frames",
    )
    for label, (path, reference) in references.items():
        location = checked_file(path, reference["frames"], reference["frames_sha256"])
        with np.load(location, allow_pickle=False) as archive:
            if (
                label == "weight_baseline"
                and "weight_baseline_frame_bytes_match" in report
            ):
                other = archive["frames"]
                same_frames = (
                    frames.dtype == other.dtype
                    and frames.shape == other.shape
                    and frames.tobytes() == other.tobytes()
                )
                require(
                    report["weight_baseline_frame_bytes_match"] == same_frames,
                    "paired frame byte summary differs",
                )
                if (
                    report["settings"].get("residual_statistics") == "producer-rms"
                    and report["case"] == "w8-panel-a16"
                ):
                    require(
                        same_frames
                        and weight_matches
                        and report.get("producer_a16_matches_weight_baseline_bytes")
                        is True,
                        "producer A16 control changed the paired trajectory/frames",
                    )
            compare_fields(
                metrics(frames, archive["frames"]),
                report["paired_pixel_fidelity"][label],
            )
    for entry in report["installed_sources"].values():
        checked_file(directory, entry["file"], entry["sha256"])
    return {
        "case_report_sha256": digest(directory / "report.json"),
        "calls_checked": len(report["calls"]),
        "steps_checked": steps,
        "totals": totals,
        "nominal_source_inventory": inventory,
        "paired_pixel_fidelity": report["paired_pixel_fidelity"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--reference-case", type=Path)
    parser.add_argument("--weight-baseline-case", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(
        not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT),
        "commit audit source before producing evidence",
    )
    references = {
        label: (path, complete_report(path))
        for label, path in [
            ("native", args.reference_case),
            ("weight_baseline", args.weight_baseline_case),
        ]
        if path is not None
    }
    require(not args.output.exists(), "preserve existing audit outputs")
    result = audit_case(args.case, args.capture, references)
    result.update(
        status="complete",
        scope=__doc__,
        experiments={
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "dirty": False,
        },
        source_sha256={
            name: digest(ROOT / "scripts" / name)
            for name in (
                "audit_ltx_adaptive_projection.py",
                "array_evidence_audit.py",
                "campaign_source_audit.py",
                "rms_norm_audit.py",
            )
        },
        limitations=[
            "Saved observations and native network outputs inherited, not re-executed",
            "Actual RMS means/domain flags and tensor-version binding inherited; recorded FP32 lower arithmetic and fallback decisions are replayed",
            "No source-code, receiving-GEMM or actual PRNG replay for this full-model run",
            "Nominal code inventory excludes headers, masks, alignment, port costs and observed Torch storage",
            "Logical K256 INT8 receiving geometry is proposed, not established by FP8 support",
            "Pixel fidelity and vector counts do not certify task quality or energy",
        ],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "calls_checked",
                    "steps_checked",
                    "totals",
                    "nominal_source_inventory",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
