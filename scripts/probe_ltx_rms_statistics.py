"""Probe public versioned producer statistics on all saved native LTX rows.

Read-only CPU replay, not an instrumented complete modified generation. The
separate ordinary RMSNorm call is a validation control, not deployed work.
"""

import argparse
import inspect
import json
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]

from diffusers.models.normalization import RMSNorm
import numpy as np
import torch

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from ltx_rms_statistics import SUPPORTED_FORWARD_SHA256, observe
from projection_probe_data import arrays
from projection_observer_evidence import TOLERANCES, indexed_calls, native_inputs
from projection_risk_torch import Geometry, current_row_gate, observe_row


@torch.no_grad()
def run(args):
    if args.threads < 1:
        raise ValueError("a positive CPU thread count is required")
    torch.set_num_threads(args.threads)
    capture_root, probe_root, out = args.capture, args.probe, args.output
    capture, probe = native_inputs(capture_root, probe_root, args.probe_audit)
    parent_audit = args.probe_audit / "report.json"
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        "producer_sha256": digest(Path(__file__)),
        **source_provenance(
            MAIN,
            (
                "probe_ltx_rms_statistics.py",
                "projection_observer_evidence.py",
                "ltx_rms_statistics.py",
                "rms_norm_statistics.py",
                "projection_risk_torch.py",
                "block_scale_formats.py",
                "projection_probe_data.py",
                "experiment_evidence.py",
                "array_evidence_audit.py",
            ),
        ),
        "capture_report_sha256": digest(capture_root / "report.json"),
        "probe_report_sha256": digest(probe_root / "report.json"),
        "probe_audit_sha256": digest(parent_audit),
        "rms_forward_sha256": SUPPORTED_FORWARD_SHA256,
        "rms_source_file_sha256": digest(Path(inspect.getfile(RMSNorm))),
        "calls": [],
        "settings": {
            "tolerances": list(TOLERANCES),
            "threads": args.threads,
            "device": "cpu",
        },
        "rows": 0,
        "invalid_rows": 0,
        "minimum_lower_to_exact_ratio": 1.0,
        "logical_residual_norm_values_avoided": 0,
        "mean_values_exported": 0,
        "policies": {
            str(t): {
                "exact_accepted": 0,
                "producer_accepted": 0,
                "lost_rows": 0,
                "new_rows": 0,
            }
            for t in TOLERANCES
        },
        "limitations": [
            "CPU sampled native rows only; no changed generator trajectory",
            "Domain flags are additional prototype operations, not fused target instructions",
            "Means are matched to ordinary versioned tensors; direct .data/external writes are forbidden",
            "No physical traffic, cycles, energy, independence or final-quality certificate",
        ],
    }
    target = out / "report.json"
    save_report(target, report)
    weights = {w["checkpoint_key"]: arrays(probe_root, w) for w in probe["weights"]}
    source_calls = indexed_calls(capture)
    try:
        for entry in probe["calls"]:
            captured = source_calls[entry["checkpoint_key"], entry["step"]]
            inputs = arrays(capture_root, captured)
            residual = torch.from_numpy(inputs["skip_rows"]).bfloat16()
            source = torch.from_numpy(inputs["source_rows"]).bfloat16()
            assert residual.float().numpy().tobytes() == inputs["skip_rows"].tobytes()
            assert source.float().numpy().tobytes() == inputs["source_rows"].tobytes()
            n = residual.shape[-1]
            module = RMSNorm(n, eps=1e-6, elementwise_affine=False)
            before = module(residual)
            after, observation = observe(module, residual)
            assert (
                before.view(torch.int16).numpy().tobytes()
                == after.view(torch.int16).numpy().tobytes()
            )
            statistic = observation.consume(residual)
            metadata = weights[entry["checkpoint_key"]]
            geometry = Geometry(
                torch.from_numpy(metadata["panel_frobenius_squared"]),
                torch.from_numpy(metadata["panel_spectral_squared_upper"]),
                source.shape[-1],
                n,
            )
            gate_rows = inputs["gate_rows"]
            assert np.array_equal(
                gate_rows, np.repeat(gate_rows[:1], len(gate_rows), axis=0)
            )
            gate = current_row_gate(geometry, torch.from_numpy(gate_rows[0]).bfloat16())
            exact = observe_row(source, residual, geometry, gate)
            supplied = observe_row(
                source, residual, geometry, gate, residual_budget=statistic
            )
            assert torch.equal(exact.bound_squared, supplied.bound_squared)
            assert (supplied.residual_squared <= exact.residual_squared).all()
            saved = dict(
                ordinary_norm_bits=before.view(torch.int16).numpy(),
                observed_norm_bits=after.view(torch.int16).numpy(),
                mean=statistic.mean.numpy(),
                lower=statistic.lower.numpy(),
                valid=statistic.valid.numpy(),
                bound_squared=supplied.bound_squared.numpy(),
                reference_norm_squared=exact.residual_squared.numpy(),
            )
            policies = {}
            for tolerance in TOLERANCES:
                original = exact.accept(tolerance).numpy()
                changed = supplied.accept(tolerance).numpy()
                assert not np.any(changed & ~original)
                saved[f"selected_exact_{tolerance}"] = original
                saved[f"selected_producer_{tolerance}"] = changed
                counts = {
                    "exact_accepted": int(original.sum()),
                    "producer_accepted": int(changed.sum()),
                    "lost_rows": int((original & ~changed).sum()),
                    "new_rows": int((changed & ~original).sum()),
                }
                policies[str(tolerance)] = counts
                for key, value in counts.items():
                    report["policies"][str(tolerance)][key] += value
            name = f"call{len(report['calls']):04d}.npz"
            np.savez_compressed(out / name, **saved)
            report["calls"].append(
                {
                    "step": entry["step"],
                    "block": entry["block"],
                    "operation": entry["operation"],
                    "checkpoint_key": entry["checkpoint_key"],
                    "capture_arrays": captured["arrays"],
                    "capture_arrays_sha256": captured["arrays_sha256"],
                    "arrays": name,
                    "arrays_sha256": digest(out / name),
                    "width": n,
                    "source_version_checked": True,
                    "policies": policies,
                }
            )
            report["rows"] += len(residual)
            report["invalid_rows"] += int((~statistic.valid).sum())
            report["minimum_lower_to_exact_ratio"] = min(
                report["minimum_lower_to_exact_ratio"],
                float(
                    torch.where(
                        exact.residual_squared[:, 0] > 0,
                        statistic.lower.double() / exact.residual_squared[:, 0],
                        torch.ones_like(exact.residual_squared[:, 0]),
                    ).min()
                ),
            )
            report["logical_residual_norm_values_avoided"] += residual.numel()
            report["mean_values_exported"] += len(residual)
            save_report(target, report)
        report["status"] = "complete"
        save_report(target, report)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k
                    in (
                        "status",
                        "rows",
                        "invalid_rows",
                        "policies",
                        "minimum_lower_to_exact_ratio",
                        "logical_residual_norm_values_avoided",
                        "mean_values_exported",
                    )
                },
                indent=2,
            )
        )
    except Exception as error:
        report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save_report(target, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "probe", "probe-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
