"""Established deterministic norm baseline against the known carried residual.

No random bits or receiving reference product enter the decision. Actual RNE
output errors are read only afterwards from the independently audited probe.
This differs from the older posterior relative-to-unknown-output denominator.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
EXPERIMENTS = ROOT.parents[1] / "code/tensor-inference-experiments"
CAPTURE = EXPERIMENTS / "results/sana-projection-capture-20261202"
PROBE = EXPERIMENTS / "results/sana-stochastic-projection-probe-20261202"
OUT = ROOT / "sana-deterministic-residual-gate-control-20261202"


def main():
    OUT.mkdir(exist_ok=False)
    capture = json.loads((CAPTURE / "report.json").read_text())
    probe = json.loads((PROBE / "report.json").read_text())
    report = {
        "status": "running",
        "scope": __doc__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "capture_report_sha256": hashlib.sha256(
            (CAPTURE / "report.json").read_bytes()
        ).hexdigest(),
        "probe_report_sha256": hashlib.sha256(
            (PROBE / "report.json").read_bytes()
        ).hexdigest(),
        "calls": [],
    }
    target = OUT / "report.json"

    def save():
        target.write_text(json.dumps(report, indent=2) + "\n")

    save()
    metadata = {w["block"]: w for w in probe["weights"]}
    for native, numerical in zip(capture["calls"], probe["calls"], strict=True):
        with np.load(CAPTURE / native["arrays"]) as z:
            source = z["source_rows"].astype(np.float64)
            gate = z["gate"].astype(np.float64)[0]
        with np.load(PROBE / numerical["arrays"]) as z:
            scale = np.repeat(z["source_scales"], 256, axis=1)[:, : source.shape[1]]
            residual = z["residual_panel_squared"]
            actual_error = z["rne_gated_error_panel_squared"]
        with np.load(PROBE / metadata[native["block"]]["arrays"]) as z:
            spectral = z["panel_spectral_squared_upper"]
        e2 = np.square(np.rint(source / scale) * scale - source).sum(axis=1)
        h2 = np.array(
            [
                np.square(gate[left : left + 128]).max()
                for left in range(0, len(gate), 128)
            ]
        )
        bound = e2[:, None] * (h2 * spectral)
        assert np.all(actual_error <= bound * (1 + 1e-10) + 1e-14)
        policies = []
        arrays = {
            "source_rne_error_norm_squared": e2,
            "bound_squared": bound,
            "rne_gated_error_panel_squared": actual_error,
            "residual_panel_squared": residual,
        }
        for tolerance in probe["settings"]["tolerances"]:
            selected = bound <= tolerance**2 * residual
            arrays[f"accepted_{tolerance}"] = selected
            policies.append(
                {
                    "tolerance": tolerance,
                    "accepted_windows": int(selected.sum()),
                    "total_windows": selected.size,
                    "all_int8_rows": int(np.all(selected, axis=1).sum()),
                }
            )
        filename = numerical["arrays"]
        np.savez_compressed(OUT / filename, **arrays)
        report["calls"].append(
            {
                "call": numerical["call"],
                "block": numerical["block"],
                "rows": numerical["rows"],
                "arrays": filename,
                "policies": policies,
            }
        )
        save()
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
        for tolerance in probe["settings"]["tolerances"]
    ]
    report["status"] = "complete"
    save()
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
