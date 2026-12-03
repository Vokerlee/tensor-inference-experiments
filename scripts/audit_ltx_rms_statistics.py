"""Independent NumPy replay of every versioned RMS native-row experiment."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]

import numpy as np

from array_evidence_audit import digest
from campaign_source_audit import verify_source
from experiment_evidence import save_report, source_provenance
from projection_probe_data import arrays
from projection_observer_evidence import TOLERANCES, indexed_calls, native_inputs
from audit_stochastic_projection import reference_step
from rms_norm_audit import (
    FORWARD_SHA256,
    exact_squared_norm,
    lower_from_mean,
    verify_native_row_domain,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(args):
    capture_root, probe_root = args.capture, args.probe
    evidence_root, out = args.evidence, args.output
    capture, probe = native_inputs(capture_root, probe_root, args.probe_audit)
    evidence = json.loads((evidence_root / "report.json").read_text())
    require(evidence["status"] == "complete", "complete producer evidence required")
    require(
        evidence["probe_audit_sha256"] == digest(args.probe_audit / "report.json"),
        "producer probe audit changed",
    )
    require(
        evidence["capture_report_sha256"] == digest(capture_root / "report.json")
        and evidence["probe_report_sha256"] == digest(probe_root / "report.json"),
        "changed parent report",
    )
    require(
        evidence["rms_forward_sha256"] == FORWARD_SHA256,
        "unknown RMS forward implementation",
    )
    verify_source(evidence, MAIN)
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        "auditor_sha256": digest(Path(__file__)),
        **source_provenance(
            MAIN,
            (
                "audit_ltx_rms_statistics.py",
                "audit_stochastic_projection.py",
                "projection_observer_evidence.py",
                "rms_norm_audit.py",
                "array_evidence_audit.py",
                "experiment_evidence.py",
                "projection_probe_data.py",
                "campaign_source_audit.py",
            ),
        ),
        "evidence_report_sha256": digest(evidence_root / "report.json"),
        "calls_checked": 0,
        "rows_checked": 0,
        "normalization_output_values_checked": 0,
        "invalid_rows_checked": 0,
        "policies": {
            str(t): {key: 0 for key in evidence["policies"][str(t)]} for t in TOLERANCES
        },
        "policies_checked": 0,
        "exact_rational_lower_rows_checked": 0,
        "fp64_reference_nonidentical_rows": 0,
        "minimum_lower_to_exact_ratio": 1.0,
        "limitations": [
            "Saved actual CPU mean and original native inputs are inherited; original GPU reduction is not re-executed",
            "Tensor-version binding inherited from execution; stale/mapping cases separately covered by tests",
            "No full-model quality or hardware traffic/energy claim",
        ],
    }
    target = out / "report.json"
    save_report(target, report)
    calls = indexed_calls(capture)
    weights = {w["checkpoint_key"]: arrays(probe_root, w) for w in probe["weights"]}
    try:
        require(
            len(evidence["calls"]) == len(capture["calls"])
            and {(c["checkpoint_key"], c["step"]) for c in evidence["calls"]}
            == set(calls),
            "native call inventory differs",
        )
        for entry in evidence["calls"]:
            parent = calls[entry["checkpoint_key"], entry["step"]]
            require(
                entry["capture_arrays"] == parent["arrays"]
                and entry["capture_arrays_sha256"] == parent["arrays_sha256"],
                "source row link changed",
            )
            native = arrays(capture_root, parent)
            saved = arrays(evidence_root, entry)
            require(
                entry["source_version_checked"] is True,
                "source version check not recorded",
            )
            ordinary, observed = (
                saved["ordinary_norm_bits"],
                saved["observed_norm_bits"],
            )
            require(
                ordinary.dtype == observed.dtype == np.int16
                and ordinary.shape == observed.shape == native["skip_rows"].shape
                and ordinary.tobytes() == observed.tobytes(),
                "normalization control output bytes differ",
            )
            report["normalization_output_values_checked"] += ordinary.size
            residual = native["skip_rows"]
            width = residual.shape[-1]
            require(width == entry["width"], "row width changed")
            exact = verify_native_row_domain(
                residual, saved["mean"], saved["valid"], width
            )
            lower = lower_from_mean(saved["mean"], saved["valid"], width)
            require(
                lower.dtype == saved["lower"].dtype
                and lower.tobytes() == saved["lower"].tobytes(),
                "producer lower replay differs",
            )
            rational = [exact_squared_norm(row) for row in residual]
            rounded = np.array([float(value) for value in rational])
            saved_reference = saved["reference_norm_squared"][:, 0]
            gamma64 = len(residual[0]) * 2.0**-53 / (1 - len(residual[0]) * 2.0**-53)
            require(
                np.allclose(rounded, saved_reference, rtol=gamma64, atol=0),
                "saved FP64 norm exceeds positive-sum rounding bound",
            )
            report["fp64_reference_nonidentical_rows"] += int(
                np.count_nonzero(rounded != saved_reference)
            )
            for i, value in enumerate(rational):
                if saved["valid"][i]:
                    require(
                        Fraction(float(lower[i])) <= value,
                        "producer lower exceeds exact rational squared norm",
                    )
                    report["exact_rational_lower_rows_checked"] += 1
            exact = rounded
            metadata = weights[entry["checkpoint_key"]]
            gates = native["gate_rows"].astype(np.float64)
            require(
                np.array_equal(gates, np.repeat(gates[:1], len(gates), axis=0)),
                "current gate is not broadcast",
            )
            maxima = np.array(
                [np.max(gates[0, p : p + 128] ** 2) for p in range(0, width, 128)]
            )
            d = np.sum(metadata["panel_frobenius_squared"] * maxima[None, :], axis=1)
            spectral = np.sum(metadata["panel_spectral_squared_upper"] * maxima)
            source = native["source_rows"]
            proxy = np.empty((len(source), (source.shape[1] + 255) // 256))
            for row in range(len(source)):
                for g, ki in enumerate(range(0, source.shape[1], 256)):
                    step, active = reference_step(source[row, ki : ki + 256])
                    proxy[row, g] = step**2 / 4 if active else 0
            v = proxy @ d
            l = proxy.max(axis=1) * spectral
            k = native["source_rows"].shape[-1]
            bound = 1.0625 * (2 * v + 3 * np.log(1024) * l) + 17 * k * l / 2**32
            require(
                np.allclose(
                    bound[:, None], saved["bound_squared"], rtol=2e-12, atol=1e-14
                ),
                "independent current-row bound differs",
            )
            for tolerance in TOLERANCES:
                original = bound <= tolerance**2 * exact
                changed = (bound <= tolerance**2 * lower.astype(np.float64)) & saved[
                    "valid"
                ]
                require(
                    np.array_equal(
                        original[:, None], saved[f"selected_exact_{tolerance}"]
                    )
                    and np.array_equal(
                        changed[:, None], saved[f"selected_producer_{tolerance}"]
                    ),
                    "saved policy differs",
                )
                require(not np.any(changed & ~original), "unsafe new selected rows")
                counts = {
                    "exact_accepted": int(original.sum()),
                    "producer_accepted": int(changed.sum()),
                    "lost_rows": int((original & ~changed).sum()),
                    "new_rows": int((changed & ~original).sum()),
                }
                require(
                    counts == entry["policies"][str(tolerance)],
                    "saved policy counts differ",
                )
                for key, value in counts.items():
                    report["policies"][str(tolerance)][key] += value
                report["policies_checked"] += len(changed)
            report["calls_checked"] += 1
            report["rows_checked"] += len(residual)
            report["invalid_rows_checked"] += int((~saved["valid"]).sum())
            report["minimum_lower_to_exact_ratio"] = min(
                report["minimum_lower_to_exact_ratio"],
                float(
                    np.divide(
                        lower, exact, out=np.ones_like(exact), where=exact > 0
                    ).min()
                ),
            )
            save_report(target, report)
        require(
            report["rows_checked"] == evidence["rows"], "producer row total differs"
        )
        require(
            report["policies"] == evidence["policies"], "aggregate policy counts differ"
        )
        require(
            report["invalid_rows_checked"] == evidence["invalid_rows"],
            "invalid row total differs",
        )
        require(
            report["normalization_output_values_checked"]
            == evidence["logical_residual_norm_values_avoided"]
            and report["rows_checked"] == evidence["mean_values_exported"],
            "producer semantic payload counters differ",
        )
        report["status"] = "complete"
        save_report(target, report)
        print(json.dumps(report, indent=2))
    except Exception as error:
        report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save_report(target, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "probe", "probe-audit", "evidence", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
