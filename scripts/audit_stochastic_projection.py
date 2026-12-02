#!/usr/bin/env python3
"""Independent NumPy/stdlib replay of preserved stochastic projection probes.

Does not import the quantizer, policy or Torch. Native network mathematics and
PRNG independence remain inherited; stored codes, projections and risk decisions
are independently recomputed. No whole-network/hardware certificate is claimed.
"""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from array_evidence_audit import array_identity, digest
from campaign_source_audit import verify_source

ROOT = Path(__file__).resolve().parents[1]


def checked_arrays(directory, entry):
    relative = Path(entry["arrays"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("array path escapes the supplied directory")
    path = directory / relative
    if digest(path) != entry["arrays_sha256"]:
        raise ValueError("preserved evidence container changed")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-14)


def reference_step(values):
    maximum = float(np.max(np.abs(values)))
    if maximum == 0:
        return 1.0, False
    step = 2.0 ** (int(np.frexp(maximum)[1]) - 8)
    while 127 * step < maximum:
        step *= 2
    while 127 * (step / 2) >= maximum:
        step /= 2
    return step, True


def panels(values):
    return np.array(
        [
            values[:, start : start + 128].sum(axis=1)
            for start in range(0, values.shape[1], 128)
        ]
    ).T


def independent_weights(native):
    k, n = native.shape
    weight = np.empty_like(native)
    exponents = np.empty(((k + 255) // 256, (n + 127) // 128), dtype=np.int16)
    norms = np.zeros(exponents.shape)
    for ki, start in enumerate(range(0, k, 256)):
        for ni, left in enumerate(range(0, n, 128)):
            part = native[start : start + 256, left : left + 128]
            step, _ = reference_step(part)
            quantized = np.rint(part / step)
            assert np.max(np.abs(quantized)) <= 127
            reconstructed = quantized * step
            weight[start : start + 256, left : left + 128] = reconstructed
            exponents[ki, ni] = int(np.frexp(step)[1]) - 1
            u = np.finfo(np.float64).eps / 2
            gamma = (part.size + 1) * u / (1 - (part.size + 1) * u)
            squared = np.square(reconstructed).sum()
            norms[ki, ni] = (
                np.nextafter(squared * (1 + 4 * gamma), np.inf) if squared else 0
            )
    spectral = []
    u = np.finfo(np.float64).eps / 2
    for left in range(0, n, 128):
        part = weight[:, left : left + 128]
        gram = part.T @ part
        magnitude = np.abs(part)
        gk = k * u / (1 - k * u)
        gn = part.shape[1] * u / (1 - part.shape[1] * u)
        error_row = magnitude.T @ magnitude.sum(axis=1)
        bound = (
            np.abs(gram).sum(axis=1).max() + gk * error_row.max() * (1 + gk + gn)
        ) * (1 + 4 * gn)
        spectral.append(np.nextafter(bound, np.inf) if bound else 0)
    return weight, exponents, norms, np.asarray(spectral)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    capture = json.loads((args.capture / "report.json").read_text())
    probe = json.loads((args.probe / "report.json").read_text())
    if (
        capture["status"] != "complete"
        or not capture["read_only_capture_matches_native_bytes"]
    ):
        raise ValueError("complete native byte-checked capture required")
    if probe["capture_report_sha256"] != digest(args.capture / "report.json"):
        raise ValueError("probe belongs to a different capture")
    verify_source(probe, ROOT)
    verify_source(
        {
            "status": "complete",
            "experiments": {"commit": capture["experiments_commit"], "dirty": False},
            "source_sha256": capture["source_files"],
        },
        ROOT,
    )
    if any(
        probe["settings"][key] != expected
        for key, expected in [("k_group", 256), ("n_panel", 128), ("random_bits", 16)]
    ):
        raise ValueError("unsupported probe geometry or probability resolution")
    if bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)):
        raise ValueError("commit independent audit source before producing evidence")
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / "report.json"
    report = {
        "status": "running",
        "scope": __doc__,
        "experiments": {
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "dirty": False,
        },
        "source_sha256": {
            name: digest(ROOT / "scripts" / name)
            for name in (
                "audit_stochastic_projection.py",
                "array_evidence_audit.py",
                "campaign_source_audit.py",
            )
        },
        "capture_report_sha256": digest(args.capture / "report.json"),
        "probe_report_sha256": digest(args.probe / "report.json"),
        "weights_checked": 0,
        "calls_checked": 0,
        "rows_checked": 0,
        "stochastic_draws_checked": 0,
        "realized_code_values_checked": 0,
        "limitations": [
            "Native network forward/capture alignment inherited; repeated latent bytes checked",
            "Realized stochastic codes checked, mathematical PRNG independence inherited",
            "FP64 replay is not a rigorous target-hardware arithmetic or final-task certificate",
        ],
    }

    def save():
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(target)

    save()
    prepared = {}
    try:
        for field, name in [
            ("latent_arrays_sha256", "latent.npz"),
            ("repeat_latent_sha256", "repeat-latent.npz"),
        ]:
            if digest(args.capture / name) != capture[field]:
                raise ValueError("preserved native latent changed")
        with np.load(args.capture / "latent.npz") as z, np.load(
            args.capture / "repeat-latent.npz"
        ) as q:
            assert (
                z["latent"].shape == q["latent"].shape
                and z["latent"].dtype == q["latent"].dtype
                and z["latent"].tobytes() == q["latent"].tobytes()
            )
        for native_entry, prepared_entry in zip(
            capture["weights"], probe["weights"], strict=True
        ):
            assert native_entry["block"] == prepared_entry["block"]
            native = checked_arrays(args.weights or args.capture, native_entry)[
                "weight"
            ]
            assert array_identity(native) == native_entry["weight_identity"]
            weight, exponents, norms, spectral = independent_weights(
                native.T.astype(np.float64)
            )
            assert array_identity(weight) == prepared_entry["fixed_weight_identity"]
            saved = checked_arrays(args.probe, prepared_entry)
            np.testing.assert_array_equal(exponents, saved["weight_pot_exponents"])
            close(norms, saved["panel_frobenius_squared"])
            close(spectral, saved["panel_spectral_squared_upper"])
            prepared[native_entry["block"]] = weight, norms, spectral
            report["weights_checked"] += 1
            save()
        for index, (entry, numerical) in enumerate(
            zip(capture["calls"], probe["calls"], strict=True)
        ):
            assert entry["block"] == numerical["block"]
            data = checked_arrays(args.capture, entry)
            saved = checked_arrays(args.probe, numerical)
            weight, norms, spectral = prepared[entry["block"]]
            source = data["source_rows"].astype(np.float64)
            gate = data["gate"].astype(np.float64)[0]
            total_rows = entry["input_shape"][0] * np.prod(entry["input_shape"][2:])
            np.testing.assert_array_equal(
                data["indices"],
                np.rint(np.linspace(0, total_rows - 1, len(source))).astype(np.int64),
            )
            scales = np.empty((len(source), norms.shape[0]))
            active = np.empty_like(scales, dtype=bool)
            expanded = np.empty_like(source)
            for row, values in enumerate(source):
                for ki, start in enumerate(range(0, len(values), 256)):
                    step, used = reference_step(values[start : start + 256])
                    scales[row, ki] = step
                    active[row, ki] = used
                    expanded[row, start : start + 256] = step
            close(scales, saved["source_scales"])
            np.testing.assert_array_equal(active, saved["source_active"])
            reference = source @ weight
            close(reference, saved["reference_projection"])
            residual = panels(np.square(data["skip_rows"].astype(np.float64)))
            close(residual, saved["residual_panel_squared"])
            nearest = np.rint(source / expanded) * expanded
            close(
                panels(np.square((nearest @ weight - reference) * gate)),
                saved["rne_gated_error_panel_squared"],
            )
            floor = np.floor(source / expanded)
            probability = np.rint((source / expanded - floor) * 65536).astype(np.int64)
            for draw, codes in enumerate(saved["sr16_codes"]):
                assert codes.dtype == np.int8 and np.all(
                    (codes == floor) | (codes == floor + 1)
                )
                assert np.all(codes[probability == 0] == floor[probability == 0])
                assert np.all(
                    codes[probability == 65536] == floor[probability == 65536] + 1
                )
                delta = (
                    (codes.astype(np.float64) * expanded) @ weight - reference
                ) * gate
                close(
                    panels(np.square(delta)),
                    saved["sr16_gated_error_panel_squared"][draw],
                )
                report["stochastic_draws_checked"] += 1
                report["realized_code_values_checked"] += codes.size
            h2 = np.array(
                [
                    np.square(gate[left : left + 128]).max()
                    for left in range(0, len(gate), 128)
                ]
            )
            proxy = scales**2 / 4 * active
            v = (proxy @ norms) * h2
            l = proxy.max(axis=1)[:, None] * (h2 * spectral)
            q = 2 * v + 3 * np.log(len(h2) / probe["settings"]["alpha_row"]) * l
            bias = source.shape[1] * l / 2**32
            finite = 1.0625 * q + 17 * bias
            for key, value in [
                ("trace_upper", v),
                ("spectral_upper", l),
                ("ideal_bound_squared", q),
                ("bias_squared_upper", bias),
                ("bound_squared", finite),
            ]:
                close(value, saved[key])
            if probe["settings"].get("deterministic_baseline"):
                source_error2 = np.square(nearest - source).sum(axis=1)
                deterministic = source_error2[:, None] * (h2 * spectral)
                close(source_error2, saved["source_rne_error_norm_squared"])
                close(deterministic, saved["rne_deterministic_bound_squared"])
            for tolerance in probe["settings"]["tolerances"]:
                selected = finite <= tolerance**2 * residual
                if probe["settings"].get("deterministic_baseline"):
                    deterministic_selected = deterministic <= tolerance**2 * residual
                    np.testing.assert_array_equal(
                        deterministic_selected,
                        saved[f"deterministic_accepted_{tolerance}"],
                    )
                    deterministic_policy = next(
                        p
                        for p in numerical["deterministic_policies"]
                        if p["tolerance"] == tolerance
                    )
                    assert deterministic_policy["accepted_windows"] == int(
                        deterministic_selected.sum()
                    )
                    assert (
                        deterministic_policy["total_windows"]
                        == deterministic_selected.size
                    )
                    assert deterministic_policy["all_int8_rows"] == int(
                        np.all(deterministic_selected, axis=1).sum()
                    )

                np.testing.assert_array_equal(selected, saved[f"accepted_{tolerance}"])
                policy = next(
                    p for p in numerical["policies"] if p["tolerance"] == tolerance
                )
                assert (
                    policy["accepted_windows"] == int(selected.sum())
                    and policy["total_windows"] == selected.size
                )
                assert policy["all_int8_rows"] == int(np.all(selected, axis=1).sum())
                violations = (
                    saved["sr16_gated_error_panel_squared"] > tolerance**2 * residual
                )[:, selected]
                assert policy[
                    "observed_draw_budget_violations_in_accepted_windows"
                ] == int(violations.sum())
            report["calls_checked"] += 1
            report["rows_checked"] += len(source)
            save()
            print("CALL", index, flush=True)
        for summary in probe["summary"]:
            matches = [
                p
                for c in probe["calls"]
                for p in c["policies"]
                if p["tolerance"] == summary["tolerance"]
            ]
            for key in ("accepted_windows", "total_windows", "all_int8_rows"):
                assert summary[key] == sum(p[key] for p in matches)
        if probe["settings"].get("deterministic_baseline"):
            for summary in probe["deterministic_summary"]:
                matches = [
                    p
                    for c in probe["calls"]
                    for p in c["deterministic_policies"]
                    if p["tolerance"] == summary["tolerance"]
                ]
                for key in ("accepted_windows", "total_windows", "all_int8_rows"):
                    assert summary[key] == sum(p[key] for p in matches)
        report["status"] = "complete"
        save()
        print(json.dumps(report), flush=True)
    except Exception as error:
        report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save()
        raise


if __name__ == "__main__":
    main()
