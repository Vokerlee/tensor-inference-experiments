#!/usr/bin/env python3
"""Probe current-input stochastic projection bounds on preserved native samples.

All extra FP64 products here are numerical diagnostics, never controller inputs.
Fixed W8/POT preparation is data-independent. This does not execute a modified
complete generator or certify returned BF16 outputs/target hardware energy.
"""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from campaign_source_audit import verify_source
from projection_probe_data import arrays, fixed_weight, load_capture, source_grid
from stochastic_projection_risk import (
    accept,
    current_gate,
    deterministic_bound,
    estimate,
    prepare_geometry,
    rounding_proxy,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "probe_stochastic_projection.py",
    "projection_probe_data.py",
    "stochastic_projection_risk.py",
    "array_evidence_audit.py",
    "campaign_source_audit.py",
)


def save(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def panel_squared(values, panel_width=128):
    return np.array(
        [
            np.square(values[:, left : left + panel_width]).sum(axis=1)
            for left in range(0, values.shape[1], panel_width)
        ]
    ).T


def diagnostic_call(data, weight, *, generator, draws, device):
    """References and realized finite-RNG codes; never used to set a decision."""
    source = data["source_rows"].astype(np.float64)
    scales, active, expanded = source_grid(source)
    source_gpu = torch.from_numpy(source).to(device)
    weight_gpu = torch.from_numpy(weight).to(device)
    expanded_gpu = torch.from_numpy(expanded).to(device)
    gate = data["gate"].astype(np.float64)
    if gate.shape != (1, weight.shape[1]):
        raise ValueError("this capture adapter expects one native batch per call")
    gate = gate[0]
    reference = source_gpu @ weight_gpu
    coordinates = source_gpu / expanded_gpu
    floor = torch.floor(coordinates)
    fraction = coordinates - floor
    threshold = torch.round(fraction * 65536).to(torch.int64)
    nearest = torch.round(coordinates) * expanded_gpu
    nearest_error = (nearest @ weight_gpu - reference).cpu().numpy() * gate
    sample_codes = []
    errors = []
    for _ in range(draws):
        random = torch.randint(
            0, 65536, fraction.shape, generator=generator, device=device
        )
        codes = floor + (random < threshold)
        sample_codes.append(codes.to(torch.int8).cpu().numpy())
        difference = (
            (codes * expanded_gpu) @ weight_gpu - reference
        ).cpu().numpy() * gate
        errors.append(panel_squared(difference))
    return {
        "source_rne_error_norm_squared": np.square(nearest.cpu().numpy() - source).sum(
            axis=1
        ),
        "source_scales": scales,
        "source_active": active,
        "residual_panel_squared": panel_squared(data["skip_rows"].astype(np.float64)),
        "reference_projection": reference.cpu().numpy(),
        "rne_gated_error_panel_squared": panel_squared(nearest_error),
        "sr16_gated_error_panel_squared": np.asarray(errors),
        "sr16_codes": np.asarray(sample_codes),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--seed", type=int, default=830291)
    parser.add_argument("--alpha-row", type=float, default=2**-10)
    parser.add_argument(
        "--tolerances", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1]
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if (
        args.draws < 1
        or not 0 < args.alpha_row < 1
        or any(not 0 <= t < 1 for t in args.tolerances)
    ):
        raise ValueError(
            "positive draw count and finite local probabilities/tolerances required"
        )
    capture = load_capture(args.capture)
    verify_source(
        {
            "status": "complete",
            "experiments": {"commit": capture["experiments_commit"], "dirty": False},
            "source_sha256": capture["source_files"],
        },
        ROOT,
    )
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
    if dirty:
        raise ValueError("commit experiment source changes before producing evidence")
    weights_directory = args.weights or args.capture
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        "experiments": {
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "dirty": dirty,
        },
        "source_sha256": {name: digest(ROOT / "scripts" / name) for name in SOURCES},
        "capture_report_sha256": digest(args.capture / "report.json"),
        "settings": {
            "k_group": 256,
            "n_panel": 128,
            "random_bits": 16,
            "draws": args.draws,
            "seed": args.seed,
            "alpha_row": args.alpha_row,
            "tolerances": args.tolerances,
            "device": args.device,
            "deterministic_baseline": True,
        },
        "limitations": [
            "Local pre-store probability model only; no complete-model task-quality claim",
            "Independent ideal random bits assumed; PRNG independence and target arithmetic unproved",
            "Fixed W8 model differs from native weights",
            "All extra numerical reference products are research-only",
            "Accepted output windows are not physical SRAM traffic or energy",
        ],
        "weights": [],
        "calls": [],
    }
    target = args.output / "report.json"
    save(target, report)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    prepared = {}
    try:
        for entry in capture["weights"]:
            native = arrays(weights_directory, entry)["weight"].T
            weight, exponents = fixed_weight(native)
            geometry = prepare_geometry(weight)
            prepared[entry["block"]] = weight, geometry
            filename = f'weight{entry["block"]:02d}-metadata.npz'
            np.savez_compressed(
                args.output / filename,
                panel_frobenius_squared=geometry.panel_frobenius_squared,
                panel_spectral_squared_upper=geometry.panel_spectral_squared_upper,
                weight_pot_exponents=exponents,
            )
            report["weights"].append(
                {
                    "block": entry["block"],
                    "fixed_weight_identity": array_identity(weight),
                    "arrays": filename,
                    "arrays_sha256": digest(args.output / filename),
                    "metadata_fp32_bytes": 4
                    * (
                        geometry.panel_frobenius_squared.size
                        + geometry.panel_spectral_squared_upper.size
                    ),
                }
            )
            save(target, report)
        for index, entry in enumerate(capture["calls"]):
            data = arrays(args.capture, entry)
            weight, geometry = prepared[entry["block"]]
            numerical = diagnostic_call(
                data, weight, generator=generator, draws=args.draws, device=args.device
            )
            gate = current_gate(
                geometry, data["gate"].astype(np.float64)[0], alpha=args.alpha_row
            )
            bounds = estimate(
                rounding_proxy(numerical["source_scales"], numerical["source_active"]),
                gate,
            )
            numerical.update(
                trace_upper=bounds.trace_upper,
                spectral_upper=bounds.spectral_upper,
                bound_squared=bounds.finite_squared,
                ideal_bound_squared=bounds.ideal_squared,
                bias_squared_upper=bounds.bias_squared_upper,
            )
            deterministic = deterministic_bound(
                numerical["source_rne_error_norm_squared"], gate
            )
            numerical["rne_deterministic_bound_squared"] = deterministic
            deterministic_policies = []
            policies = []
            for tolerance in args.tolerances:
                selected = accept(
                    bounds, numerical["residual_panel_squared"], tolerance
                )
                numerical[f"accepted_{tolerance}"] = selected
                deterministic_selected = (
                    deterministic <= tolerance**2 * numerical["residual_panel_squared"]
                )
                numerical[f"deterministic_accepted_{tolerance}"] = (
                    deterministic_selected
                )
                deterministic_policies.append(
                    {
                        "tolerance": tolerance,
                        "accepted_windows": int(deterministic_selected.sum()),
                        "total_windows": deterministic_selected.size,
                        "all_int8_rows": int(
                            np.all(deterministic_selected, axis=1).sum()
                        ),
                    }
                )
                violations = (
                    numerical["sr16_gated_error_panel_squared"]
                    > tolerance**2 * numerical["residual_panel_squared"]
                )[:, selected]
                policies.append(
                    {
                        "tolerance": tolerance,
                        "accepted_windows": int(selected.sum()),
                        "total_windows": selected.size,
                        "all_int8_rows": int(np.all(selected, axis=1).sum()),
                        "observed_draw_budget_violations_in_accepted_windows": int(
                            violations.sum()
                        ),
                    }
                )
            filename = f'call{index:03d}-block{entry["block"]:02d}.npz'
            np.savez_compressed(args.output / filename, **numerical)
            report["calls"].append(
                {
                    "call": index,
                    "block": entry["block"],
                    "rows": len(data["source_rows"]),
                    "k": weight.shape[0],
                    "n": weight.shape[1],
                    "policies": policies,
                    "deterministic_policies": deterministic_policies,
                    "arrays": filename,
                    "arrays_sha256": digest(args.output / filename),
                }
            )
            save(target, report)
            print(
                "CALL",
                index,
                [(p["tolerance"], p["accepted_windows"]) for p in policies],
                flush=True,
            )
        report["summary"] = [
            {
                "tolerance": tolerance,
                "accepted_windows": sum(
                    p["accepted_windows"]
                    for c in report["calls"]
                    for p in c["policies"]
                    if p["tolerance"] == tolerance
                ),
                "total_windows": sum(
                    p["total_windows"]
                    for c in report["calls"]
                    for p in c["policies"]
                    if p["tolerance"] == tolerance
                ),
                "all_int8_rows": sum(
                    p["all_int8_rows"]
                    for c in report["calls"]
                    for p in c["policies"]
                    if p["tolerance"] == tolerance
                ),
            }
            for tolerance in args.tolerances
        ]
        report["deterministic_summary"] = [
            {
                "tolerance": tolerance,
                "accepted_windows": sum(
                    p["accepted_windows"]
                    for c in report["calls"]
                    for p in c["deterministic_policies"]
                    if p["tolerance"] == tolerance
                ),
                "total_windows": sum(
                    p["total_windows"]
                    for c in report["calls"]
                    for p in c["deterministic_policies"]
                    if p["tolerance"] == tolerance
                ),
                "all_int8_rows": sum(
                    p["all_int8_rows"]
                    for c in report["calls"]
                    for p in c["deterministic_policies"]
                    if p["tolerance"] == tolerance
                ),
            }
            for tolerance in args.tolerances
        ]
        report["status"] = "complete"
        save(target, report)
        print(json.dumps(report["summary"]), flush=True)
    except Exception as error:
        report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save(target, report)
        raise


if __name__ == "__main__":
    main()
