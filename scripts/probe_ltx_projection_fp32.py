"""Compare outward FP32 weighted/compact controllers on saved native LTX rows.

No modified generator, target instruction, PRNG or energy measurement. This
uses already audited producer lower budgets and fixed-weight norm metadata.
"""

import argparse
import json
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from positive_fp32 import downward_budget
from projection_probe_data import arrays
from projection_observer_evidence import (
    TOLERANCES,
    indexed_calls,
    native_inputs,
    require_parents,
)
from projection_risk_fp32 import Prepared, Gate, observe

VARIANTS = {
    "weighted-tight": (False, "tight"),
    "weighted-integer": (False, "integer"),
    "compact-tight": (True, "tight"),
    "compact-integer": (True, "integer"),
}


def run(args):
    capture_root, probe_root, rms_root = args.capture, args.probe, args.rms
    rms_audit = args.rms_audit / "report.json"
    capture, probe = native_inputs(capture_root, probe_root, args.probe_audit)
    rms = json.loads((rms_root / "report.json").read_text())
    independent = json.loads(rms_audit.read_text())
    if rms["status"] != "complete" or independent["status"] != "complete":
        raise ValueError("complete RMS producer and independent audit required")
    require_parents(rms, capture=capture_root, probe=probe_root)
    if independent["evidence_report_sha256"] != digest(rms_root / "report.json"):
        raise ValueError("RMS audit is for a different producer")
    if set(indexed_calls(rms)) != set(indexed_calls(capture)):
        raise ValueError("RMS producer call inventory differs from native capture")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        "producer_sha256": digest(Path(__file__)),
        **source_provenance(
            MAIN,
            (
                "probe_ltx_projection_fp32.py",
                "projection_observer_evidence.py",
                "projection_risk_fp32.py",
                "positive_fp32.py",
                "pot_scale_bits.py",
                "projection_probe_data.py",
                "array_evidence_audit.py",
                "experiment_evidence.py",
            ),
        ),
        "capture_report_sha256": digest(capture_root / "report.json"),
        "probe_report_sha256": digest(probe_root / "report.json"),
        "rms_report_sha256": digest(rms_root / "report.json"),
        "rms_audit_sha256": digest(rms_audit),
        "calls": [],
        "settings": {"tolerances": list(TOLERANCES), "variants": list(VARIANTS)},
        "rows": 0,
        "variants": {
            name: {
                "invalid_rows": 0,
                "maximum_bound_ratio": 1.0,
                "policies": {
                    str(t): {
                        "reference_accepted": 0,
                        "variant_accepted": 0,
                        "lost_rows": 0,
                        "new_rows": 0,
                    }
                    for t in TOLERANCES
                },
            }
            for name in VARIANTS
        },
        "metadata": [],
        "limitations": [
            "Saved current native rows, metadata and producer observations inherited",
            "FP32 arithmetic is a software reference, not a hardware certificate",
            "Provided weight norm upper bounds and statistical independent-rounding assumptions remain obligations",
            "Static FP64 metadata conversion and tolerance constants are prepared outside row evaluation",
            "Compact metadata counts are required logical values, not actual allocated NumPy memory",
            "No changed full model, physical traffic, cycles, energy or novelty claim",
        ],
    }
    target = out / "report.json"
    save_report(target, report)
    calls = indexed_calls(capture)
    native_probes = indexed_calls(probe)
    prepared = {}
    for weight in probe["weights"]:
        data = arrays(probe_root, weight)
        k, n = (
            weight["native_weight_identity"]["shape"][1],
            weight["native_weight_identity"]["shape"][0],
        )
        # The native checkpoint identity is stored in [N,K] order.
        geometry = Prepared.from_arrays(
            data["panel_frobenius_squared"], data["panel_spectral_squared_upper"], k, n
        )
        prepared[weight["checkpoint_key"]] = geometry
        g, p = geometry.frobenius.value.shape
        report["metadata"].append(
            {
                "checkpoint_key": weight["checkpoint_key"],
                "k": k,
                "n": n,
                "groups": g,
                "panels": p,
                "weighted_metadata_fp32_bytes": 4 * (g * p + p),
                "compact_metadata_fp32_bytes": 8 * p,
                "weighted_current_coefficients_per_row": g + 1,
                "compact_current_coefficients_per_row": 2,
            }
        )
    try:
        for entry in rms["calls"]:
            key = entry["checkpoint_key"], entry["step"]
            native = arrays(capture_root, calls[key])
            lower = arrays(rms_root, entry)
            original = arrays(probe_root, native_probes[key])
            geometry = prepared[key[0]]
            gates = native["gate_rows"]
            assert np.array_equal(gates, np.repeat(gates[:1], len(gates), axis=0))
            source = native["source_rows"]
            payload = {
                "lower_norm": lower["lower"],
                "lower_valid": lower["valid"],
                "reference_bound": lower["bound_squared"][:, 0],
            }
            policies = {}
            for name, (compact, logarithm) in VARIANTS.items():
                current = Gate.prepare(geometry, gates[0], compact=compact)
                result = observe(
                    source,
                    current,
                    lower["lower"],
                    lower_valid=lower["valid"],
                    logarithm=logarithm,
                )
                assert np.array_equal(
                    result.scales.astype(np.float64), original["source_scales"]
                )
                payload.update(
                    source_scales=result.scales,
                    source_active=result.active,
                    source_proxy=result.proxy,
                )
                reference = lower["bound_squared"][:, 0]
                assert np.all(
                    result.bound[result.valid].astype(np.float64)
                    >= reference[result.valid]
                )
                good = result.valid & (reference > 0)
                ratios = np.divide(
                    result.bound.astype(np.float64),
                    reference,
                    out=np.ones_like(reference),
                    where=reference > 0,
                )
                summary = report["variants"][name]
                summary["invalid_rows"] += int((~result.valid).sum())
                if good.any():
                    summary["maximum_bound_ratio"] = max(
                        summary["maximum_bound_ratio"], float(ratios[good].max())
                    )
                payload.update(
                    {
                        f"{name}_trace": result.trace,
                        f"{name}_spectral": result.spectral,
                        f"{name}_bound": result.bound,
                        f"{name}_valid": result.valid,
                    }
                )
                policies[name] = {}
                for tolerance in TOLERANCES:
                    budget, budget_valid = downward_budget(tolerance, lower["lower"])
                    selected = result.valid & budget_valid & (result.bound <= budget)
                    reference_selected = lower[f"selected_producer_{tolerance}"][:, 0]
                    assert not np.any(selected & ~reference_selected)
                    payload[f"{name}_selected_{tolerance}"] = selected
                    payload[f"budget_{tolerance}"] = budget
                    payload[f"budget_valid_{tolerance}"] = budget_valid
                    payload[f"reference_selected_{tolerance}"] = reference_selected
                    counts = {
                        "reference_accepted": int(reference_selected.sum()),
                        "variant_accepted": int(selected.sum()),
                        "lost_rows": int((reference_selected & ~selected).sum()),
                        "new_rows": int((selected & ~reference_selected).sum()),
                    }
                    policies[name][str(tolerance)] = counts
                    for field, value in counts.items():
                        summary["policies"][str(tolerance)][field] += value
            filename = f"call{len(report['calls']):04d}.npz"
            np.savez_compressed(out / filename, **payload)
            report["calls"].append(
                {
                    "checkpoint_key": key[0],
                    "step": key[1],
                    "block": entry["block"],
                    "operation": entry["operation"],
                    "rms_arrays": entry["arrays"],
                    "rms_arrays_sha256": entry["arrays_sha256"],
                    "capture_arrays": calls[key]["arrays"],
                    "capture_arrays_sha256": calls[key]["arrays_sha256"],
                    "arrays": filename,
                    "arrays_sha256": digest(out / filename),
                    "policies": policies,
                }
            )
            report["rows"] += len(source)
            save_report(target, report)
        report["status"] = "complete"
        save_report(target, report)
        print(
            json.dumps(
                {key: report[key] for key in ("status", "rows", "variants")}, indent=2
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
    for name in ("capture", "probe", "probe-audit", "rms", "rms-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
