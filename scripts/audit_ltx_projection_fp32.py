"""Exact-rational audit of outward FP32 weighted and compact risk references.

Does not import the candidate arithmetic, scale decoder or risk implementation.
Fixed-weight norm validity and the native trajectory are inherited from parents.
"""

from fractions import Fraction
import argparse
import json
import math
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1]

import numpy as np

from array_evidence_audit import digest
from campaign_source_audit import verify_source
from experiment_evidence import save_report, source_provenance
from projection_probe_data import arrays
from projection_observer_evidence import (
    TOLERANCES,
    indexed_calls,
    native_inputs,
    require_parents,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def q(value):
    return Fraction(float(value))


def run(args):
    capture_root, probe_root, rms_root = args.capture, args.probe, args.rms
    evidence_root, out = args.evidence, args.output
    capture, probe = native_inputs(capture_root, probe_root, args.probe_audit)
    rms = json.loads((rms_root / "report.json").read_text())
    independent = json.loads((args.rms_audit / "report.json").read_text())
    evidence = json.loads((evidence_root / "report.json").read_text())
    require(
        all(v["status"] == "complete" for v in (rms, independent, evidence)),
        "complete producer and RMS audit required",
    )
    require_parents(evidence, capture=capture_root, probe=probe_root, rms=rms_root)
    require_parents(rms, capture=capture_root, probe=probe_root)
    require(
        independent["evidence_report_sha256"] == digest(rms_root / "report.json")
        and evidence["rms_audit_sha256"] == digest(args.rms_audit / "report.json"),
        "RMS audit chain differs",
    )
    require(
        set(evidence["variants"])
        == {"weighted-tight", "weighted-integer", "compact-tight", "compact-integer"},
        "unsupported variant inventory",
    )
    verify_source(evidence, MAIN)
    t_tight = Fraction("6.931472301483154296875")
    for t in (t_tight, Fraction(7)):
        require(
            sum(t**i / math.factorial(i) for i in range(33)) > 1024,
            "log preset is not certified above ln1024",
        )
    out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        "auditor_sha256": digest(Path(__file__)),
        **source_provenance(
            MAIN,
            (
                "audit_ltx_projection_fp32.py",
                "projection_observer_evidence.py",
                "array_evidence_audit.py",
                "campaign_source_audit.py",
                "experiment_evidence.py",
                "projection_probe_data.py",
            ),
        ),
        "evidence_report_sha256": digest(evidence_root / "report.json"),
        "calls_checked": 0,
        "rows_checked": 0,
        "source_groups_checked": 0,
        "risk_bounds_checked": 0,
        "budget_decisions_checked": 0,
        "v1_common_arrays_checked": 0,
        "variants": {
            name: {
                "policies": {
                    str(t): {
                        "reference_accepted": 0,
                        "variant_accepted": 0,
                        "lost_rows": 0,
                        "new_rows": 0,
                    }
                    for t in TOLERANCES
                }
            }
            for name in evidence["variants"]
        },
        "limitations": [
            "Provided fixed-weight norm metadata upper bounds and statistical rounding assumptions inherited",
            "Native source trajectory and exact-rational RMS parent audit inherited",
            "No candidate arithmetic functions or extra receiving products used",
            "This exact-enclosure replay requires a valid normal-domain corpus; other domains are refused",
            "No modified full network, physical instruction, cycles, energy or novelty claim",
        ],
    }
    target = out / "report.json"
    save_report(target, report)
    native_calls = indexed_calls(capture)
    rms_calls = indexed_calls(rms)
    static = {}
    for weight in probe["weights"]:
        data = arrays(probe_root, weight)
        f = [[q(x) for x in row] for row in data["panel_frobenius_squared"]]
        spectral = [q(x) for x in data["panel_spectral_squared_upper"]]
        static[weight["checkpoint_key"]] = (f, spectral)
    previous_root = args.compare
    previous_calls = None
    if previous_root is not None:
        previous = json.loads((previous_root / "report.json").read_text())
        require(previous["status"] == "complete", "incomplete comparison corpus")
        previous_calls = indexed_calls(previous)
        require(
            set(previous_calls) == set(indexed_calls(evidence)),
            "comparison call inventory differs",
        )
    try:
        require(
            len(evidence["calls"]) == len(capture["calls"])
            and {(c["checkpoint_key"], c["step"]) for c in evidence["calls"]}
            == set(native_calls),
            "call coverage differs",
        )
        for entry in evidence["calls"]:
            key = entry["checkpoint_key"], entry["step"]
            native = arrays(capture_root, native_calls[key])
            parent = arrays(rms_root, rms_calls[key])
            saved = arrays(evidence_root, entry)
            original = (
                arrays(previous_root, previous_calls[key])
                if previous_calls is not None
                else {}
            )
            for name, value in original.items():
                require(
                    value.shape == saved[name].shape
                    and value.dtype == saved[name].dtype
                    and value.tobytes() == saved[name].tobytes(),
                    "v2 telemetry changed an original numerical array",
                )
                report["v1_common_arrays_checked"] += 1
            require(
                saved["lower_norm"].tobytes() == parent["lower"].tobytes()
                and np.array_equal(saved["lower_valid"], parent["valid"]),
                "RMS lower source changed",
            )
            gate = native["gate_rows"]
            require(
                np.array_equal(gate, np.repeat(gate[:1], len(gate), axis=0)),
                "gate not broadcast",
            )
            h = [
                max(q(x) ** 2 for x in gate[0, p : p + 128])
                for p in range(0, gate.shape[1], 128)
            ]
            f, spectral = static[key[0]]
            d = [sum(h[p] * f[g][p] for p in range(len(h))) for g in range(len(f))]
            compact_d = sum(
                h[p] * max(f[g][p] for g in range(len(f))) for p in range(len(h))
            )
            s = sum(h[p] * spectral[p] for p in range(len(h)))
            source = native["source_rows"]
            for row in range(len(source)):
                proxy = []
                for g, ki in enumerate(range(0, source.shape[1], 256)):
                    maximum = q(np.max(np.abs(source[row, ki : ki + 256])))
                    scale = q(saved["source_scales"][row, g])
                    active = maximum > 0
                    require(
                        bool(saved["source_active"][row, g]) == active,
                        "source activity differs",
                    )
                    if active:
                        require(
                            scale > 0
                            and 127 * scale >= maximum
                            and Fraction(127, 2) * scale < maximum,
                            "source scale not minimally containing",
                        )
                        require(
                            (scale.numerator & (scale.numerator - 1)) == 0
                            and (scale.denominator & (scale.denominator - 1)) == 0,
                            "source scale not binary",
                        )
                    else:
                        require(scale == 1, "zero-group scale convention differs")
                    value = scale**2 / 4 if active else Fraction(0)
                    require(
                        q(saved["source_proxy"][row, g]) == value,
                        "source proxy not exact stated dyadic",
                    )
                    proxy.append(value)
                    report["source_groups_checked"] += 1
                for name in evidence["variants"]:
                    require(
                        saved[name + "_valid"][row],
                        "unexpected invalid row in this normal-domain corpus",
                    )
                    trace = (
                        sum(proxy) * compact_d
                        if name.startswith("compact")
                        else sum(x * y for x, y in zip(proxy, d, strict=True))
                    )
                    l = max(proxy) * s
                    t = Fraction(7) if name.endswith("integer") else t_tight
                    bound = (
                        Fraction(17, 16) * (2 * trace + 3 * t * l)
                        + Fraction(17 * source.shape[1], 2**32) * l
                    )
                    require(
                        q(saved[name + "_trace"][row]) >= trace,
                        "FP32 trace underestimated exact formula",
                    )
                    require(
                        q(saved[name + "_spectral"][row]) >= l,
                        "FP32 spectral envelope underestimated exact formula",
                    )
                    require(
                        q(saved[name + "_bound"][row]) >= bound,
                        "FP32 risk underestimated exact formula",
                    )
                    report["risk_bounds_checked"] += 1
                    for tolerance in TOLERANCES:
                        budget = saved[f"budget_{tolerance}"][row]
                        require(
                            q(budget)
                            <= q(tolerance) ** 2 * q(saved["lower_norm"][row]),
                            "FP32 budget rounded upward",
                        )
                        require(
                            saved[f"budget_valid_{tolerance}"][row],
                            "unsupported budget domain in this corpus",
                        )
                        selected = bool(
                            saved[name + "_valid"][row]
                            and saved["lower_valid"][row]
                            and saved[f"budget_valid_{tolerance}"][row]
                            and saved[name + "_bound"][row] <= budget
                        )
                        require(
                            selected == saved[f"{name}_selected_{tolerance}"][row],
                            "saved selection differs",
                        )
                        ref = bool(parent[f"selected_producer_{tolerance}"][row, 0])
                        require(
                            not selected or ref, "unexpected new row versus FP64 parent"
                        )
                        counts = report["variants"][name]["policies"][str(tolerance)]
                        counts["reference_accepted"] += int(ref)
                        counts["variant_accepted"] += int(selected)
                        counts["lost_rows"] += int(ref and not selected)
                        counts["new_rows"] += int(selected and not ref)
                        report["budget_decisions_checked"] += 1
            report["calls_checked"] += 1
            report["rows_checked"] += len(source)
            save_report(target, report)
        for name, value in report["variants"].items():
            require(
                value["policies"] == evidence["variants"][name]["policies"],
                "aggregate policy report differs",
            )
        report["status"] = "complete"
        save_report(target, report)
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "status",
                        "calls_checked",
                        "rows_checked",
                        "source_groups_checked",
                        "risk_bounds_checked",
                        "budget_decisions_checked",
                        "v1_common_arrays_checked",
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
    for name in (
        "capture",
        "probe",
        "probe-audit",
        "rms",
        "rms-audit",
        "evidence",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--compare",
        type=Path,
        help="optional completed earlier corpus for common-array byte checks",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
