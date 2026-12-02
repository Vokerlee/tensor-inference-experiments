"""CPU local-risk discovery on a byte-verified native LTX trajectory.

Fixed weights are prepared once and discarded after their three captured steps.
All extra FP64 products are research references, never deployed decision inputs.
The local pre-store contract is not whole-generator quality or target energy.
"""

from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).parent
EXPERIMENTS = ROOT.parents[1] / "code/tensor-inference-experiments"
sys.path.insert(0, str(EXPERIMENTS / "scripts"))

import numpy as np
from safetensors import safe_open
from array_evidence_audit import digest, array_identity
from projection_probe_data import fixed_weight, source_grid
from stochastic_projection_risk import (
    current_gate,
    deterministic_bound,
    estimate,
    prepare_geometry,
    rounding_proxy,
)
from ltx_decoder_capture import REPOSITORY, REVISION


TOLERANCES = (0.01, 0.02, 0.05, 0.1)


def main():
    capture_root = ROOT / "ltx-native-main-projections-20261202"
    capture = json.loads((capture_root / "report.json").read_text())
    assert capture["status"] == "complete" and capture["native_repeat_matches_bytes"]
    assert len(capture["capture_steps"]) == len(capture["repeat_steps"]) == 50
    out = ROOT / "ltx-main-projection-risk-probe-20261202"
    out.mkdir(exist_ok=False)
    checkpoint = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + REPOSITORY.replace("/", "--"))
        / "snapshots"
        / REVISION
    )
    report = {
        "status": "running",
        "scope": __doc__,
        "script_sha256": digest(Path(__file__)),
        "capture_report_sha256": digest(capture_root / "report.json"),
        "experiments_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=EXPERIMENTS, text=True
        ).strip(),
        "source_sha256": {
            name: digest(EXPERIMENTS / "scripts" / name)
            for name in (
                "stochastic_projection_risk.py",
                "projection_probe_data.py",
                "array_evidence_audit.py",
            )
        },
        "software": {name: version(name) for name in ("numpy", "torch", "safetensors")},
        "settings": {
            "k_group": 256,
            "n_panel": 128,
            "alpha_row": 2**-10,
            "draws": 8,
            "seed": 830291,
            "tolerances": TOLERANCES,
        },
        "weights": [],
        "calls": [],
    }
    target = out / "report.json"

    def save():
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(target)

    save()
    try:
        mapping_path = (
            checkpoint / "transformer/diffusion_pytorch_model.safetensors.index.json"
        )
        assert (
            digest(mapping_path)
            == capture["checkpoint_files_sha256"][
                "transformer/diffusion_pytorch_model.safetensors.index.json"
            ]
        )
        mapping = json.loads(mapping_path.read_text())["weight_map"]
        for relative, expected in capture["checkpoint_files_sha256"].items():
            if relative.startswith("transformer/"):
                assert digest(checkpoint / relative) == expected
        for weight_index, entry in enumerate(capture["weights"]):
            key = entry["checkpoint_key"]
            with safe_open(
                checkpoint / "transformer" / mapping[key], framework="pt", device="cpu"
            ) as tensors:
                native = tensors.get_tensor(key).float().numpy()
            assert list(native.shape) == entry["shape"]
            grid, exponents = fixed_weight(native.T)
            geometry = prepare_geometry(grid)
            metadata_name = f"weight{weight_index:03d}-metadata.npz"
            np.savez_compressed(
                out / metadata_name,
                weight_pot_exponents=exponents,
                panel_frobenius_squared=geometry.panel_frobenius_squared,
                panel_spectral_squared_upper=geometry.panel_spectral_squared_upper,
            )
            report["weights"].append(
                {
                    "block": entry["block"],
                    "operation": entry["operation"],
                    "checkpoint_key": key,
                    "native_weight_identity": array_identity(native),
                    "fixed_weight_identity": array_identity(grid),
                    "arrays": metadata_name,
                    "arrays_sha256": digest(out / metadata_name),
                    "metadata_fp32_bytes": 4
                    * (
                        geometry.panel_frobenius_squared.size
                        + geometry.panel_spectral_squared_upper.size
                    ),
                }
            )
            print(
                "WEIGHT", weight_index, entry["block"], entry["operation"], flush=True
            )
            calls = [c for c in capture["calls"] if c["checkpoint_key"] == key]
            assert len(calls) == len(capture["settings"]["selected_steps"])
            for call in calls:
                path = capture_root / call["arrays"]
                assert digest(path) == call["arrays_sha256"]
                with np.load(path, allow_pickle=False) as archive:
                    data = {name: archive[name] for name in archive.files}
                source = data["source_rows"].astype(np.float64)
                gates = data["gate_rows"].astype(np.float64)
                skip = data["skip_rows"].astype(np.float64)
                scales, active, expanded = source_grid(source)
                proxy = rounding_proxy(scales, active)
                residual = np.array(
                    [
                        np.square(skip[:, start : start + 128]).sum(axis=1)
                        for start in range(0, skip.shape[1], 128)
                    ]
                ).T
                nearest = np.rint(source / expanded) * expanded
                source_error2 = np.square(nearest - source).sum(axis=1)
                bounds = []
                deterministic = []
                for row in range(len(source)):
                    gate = current_gate(geometry, gates[row])
                    bounds.append(
                        estimate(proxy[row : row + 1], gate).finite_squared[0]
                    )
                    deterministic.append(
                        deterministic_bound(source_error2[row : row + 1], gate)[0]
                    )
                bounds = np.asarray(bounds)
                deterministic = np.asarray(deterministic)
                reference = source @ grid

                def panel_errors(difference):
                    return np.array(
                        [
                            np.square(difference[:, start : start + 128]).sum(axis=1)
                            for start in range(0, difference.shape[1], 128)
                        ]
                    ).T

                rne_error = panel_errors((nearest @ grid - reference) * gates)
                assert np.all(rne_error <= deterministic * (1 + 1e-10) + 1e-14)
                coordinates = source / expanded
                floor = np.floor(coordinates)
                threshold = np.rint((coordinates - floor) * 65536).astype(np.int64)
                generator = np.random.default_rng(
                    np.random.SeedSequence(
                        [
                            830291,
                            call["step"],
                            call["block"],
                            0 if call["operation"] == "self_attention_out" else 1,
                        ]
                    )
                )
                codes = []
                errors = []
                for draw in range(8):
                    quantized = floor + (
                        generator.integers(0, 65536, size=source.shape) < threshold
                    )
                    assert np.max(np.abs(quantized)) <= 127
                    codes.append(quantized.astype(np.int8))
                    errors.append(
                        panel_errors(
                            ((quantized * expanded) @ grid - reference) * gates
                        )
                    )
                codes = np.asarray(codes)
                errors = np.asarray(errors)
                values = {
                    "source_scales": scales,
                    "source_active": active,
                    "residual_panel_squared": residual,
                    "source_rne_error_norm_squared": source_error2,
                    "rne_deterministic_bound_squared": deterministic,
                    "stochastic_bound_squared": bounds,
                    "rne_gated_error_panel_squared": rne_error,
                    "sr16_codes": codes,
                    "sr16_gated_error_panel_squared": errors,
                    "reference_projection": reference,
                }
                policies = []
                for tolerance in TOLERANCES:
                    stochastic = bounds <= tolerance**2 * residual
                    fixed = deterministic <= tolerance**2 * residual
                    values[f"stochastic_accepted_{tolerance}"] = stochastic
                    values[f"deterministic_accepted_{tolerance}"] = fixed
                    policies.append(
                        {
                            "tolerance": tolerance,
                            "stochastic_accepted_windows": int(stochastic.sum()),
                            "deterministic_accepted_windows": int(fixed.sum()),
                            "total_windows": stochastic.size,
                            "all_stochastic_int8_rows": int(
                                np.all(stochastic, axis=1).sum()
                            ),
                            "any_stochastic_int8_rows": int(
                                np.any(stochastic, axis=1).sum()
                            ),
                            "observed_draw_budget_violations_in_accepted_windows": int(
                                np.sum(
                                    (errors > tolerance**2 * residual)[:, stochastic]
                                )
                            ),
                        }
                    )
                filename = f'call{len(report["calls"]):04d}-step{call["step"]:02d}-block{call["block"]:02d}-{call["operation"]}.npz'
                np.savez_compressed(out / filename, **values)
                report["calls"].append(
                    {
                        "step": call["step"],
                        "block": call["block"],
                        "operation": call["operation"],
                        "checkpoint_key": key,
                        "source_shape": list(source.shape),
                        "uniform_gate_across_sampled_rows": bool(
                            np.all(gates == gates[:1])
                        ),
                        "policies": policies,
                        "arrays": filename,
                        "arrays_sha256": digest(out / filename),
                    }
                )
                save()
                print(
                    "CALL",
                    len(report["calls"]),
                    [
                        (p["tolerance"], p["stochastic_accepted_windows"])
                        for p in policies
                    ],
                    flush=True,
                )
            del grid, native, geometry
        assert len(report["calls"]) == len(capture["calls"])
        report["summary"] = [
            {
                "tolerance": t,
                "stochastic_accepted_windows": sum(
                    p["stochastic_accepted_windows"]
                    for c in report["calls"]
                    for p in c["policies"]
                    if p["tolerance"] == t
                ),
                "deterministic_accepted_windows": sum(
                    p["deterministic_accepted_windows"]
                    for c in report["calls"]
                    for p in c["policies"]
                    if p["tolerance"] == t
                ),
                "total_windows": sum(
                    p["total_windows"]
                    for c in report["calls"]
                    for p in c["policies"]
                    if p["tolerance"] == t
                ),
            }
            for t in TOLERANCES
        ]
        report["status"] = "complete"
        save()
        print(json.dumps(report["summary"]), flush=True)
    except Exception as error:
        report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save()
        raise


if __name__ == "__main__":
    main()
