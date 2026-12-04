"""Audit tail-power statistics and screen source-error budgets on saved rows.

Tail enclosures are checked with independent exact dyadic arithmetic. The later
error-budget screen uses FP64 reductions, not a fully directed controller or a
neural-output guarantee. No receiving matrix multiplication is performed.
"""

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_ltx_source_storage import decode_reference, step_for
from bf16_tail_statistics import energy_upper, header_upper
from experiment_evidence import complete_report, save_report, source_provenance
from projection_probe_data import arrays
from rms_norm_audit import exact_squared_norm

MAIN = Path(__file__).resolve().parents[1]
TOLERANCES = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)


def audited_powers(original, compact):
    tail = (original - compact).reshape(len(original), -1, 32)
    power = energy_upper(original)
    header = header_upper(original)
    exact = np.empty(power.value.shape, dtype=np.float64)
    for cell in np.ndindex(exact.shape):
        value = exact_squared_norm(tail[cell])
        exact[cell] = float(value)
        for bound in (power, header):
            if bound.valid[cell] and Fraction(float(bound.value[cell])) < value:
                raise ValueError("claimed tail-power bound underestimates exact norm")
    return power, header, exact


def source_screen(original, compact, power, header, exact, fmt, width):
    x = original.reshape(len(original), -1, 256)
    y = compact.reshape(x.shape)
    maximum = np.max(np.abs(x), axis=-1)
    step = np.asarray(
        [step_for(float(v), fmt, width) for v in maximum.ravel()], dtype=np.float32
    ).reshape(maximum.shape)
    q = np.rint(np.divide(x, step[..., None], dtype=np.float32))
    if not np.array_equal(q, np.rint(np.divide(y, step[..., None], dtype=np.float32))):
        raise ValueError("later containing RNE query changed")
    z = q.astype(np.float64) * step[..., None].astype(np.float64)
    base = np.sum((y.astype(np.float64) - z) ** 2, axis=-1)
    direct = np.sum((x.astype(np.float64) - z) ** 2, axis=-1)
    missing = exact.reshape(*maximum.shape, 8).sum(-1)
    if not np.allclose(direct, base + missing, rtol=2e-14, atol=0):
        raise ValueError("disjoint support identity differs in FP64 diagnostic")
    norm = np.sum(x.astype(np.float64) ** 2, axis=-1)
    rows = []
    for tolerance in TOLERANCES:
        budget = tolerance**2 * norm
        reference = direct <= budget
        row = {
            "format": fmt,
            "width": width,
            "tolerance": tolerance,
            "groups": int(reference.size),
            "reference_accepted": int(reference.sum()),
        }
        for name, bound in (("stored_power", power), ("header_count", header)):
            valid = bound.valid.reshape(*maximum.shape, 8).all(-1)
            tail_upper = (
                bound.value.reshape(*maximum.shape, 8).astype(np.float64).sum(-1)
            )
            accepted = valid & (base + tail_upper <= budget)
            false_accepts = accepted & ~reference
            if false_accepts.any():
                raise ValueError("FP64 screen accepted above its reference budget")
            row.update(
                {
                    name + "_valid": int(valid.sum()),
                    name + "_accepted": int(accepted.sum()),
                    name
                    + "_reference_misses": int(np.count_nonzero(reference & ~accepted)),
                }
            )
        rows.append(row)
    return rows


def run(args):
    parent = complete_report(args.evidence)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        **source_provenance(
            MAIN,
            (
                "probe_ltx_tail_statistics.py",
                "bf16_tail_statistics.py",
                "bf16_quantizer_storage.py",
                "positive_fp32.py",
                "rms_norm_audit.py",
                "audit_ltx_source_storage.py",
                "array_evidence_audit.py",
                "projection_probe_data.py",
                "experiment_evidence.py",
            ),
        ),
        "parent_report_sha256": digest(args.evidence / "report.json"),
        "settings": {
            "cell": 32,
            "receiving_group": 256,
            "widths": [4, 6, 8],
            "formats": ["pot", "dyadic3", "linear"],
            "tolerances": list(TOLERANCES),
        },
        "calls": [],
        "totals": {},
        "policy_totals": [],
        "limitations": [
            "One native LTX input and sampled source rows; no changed-model quality or energy result",
            "Exact dyadic audit certifies only tail power, not the complete FP64 budget-screen arithmetic",
            "Budget is relative source error, not receiving/output/network error; no matrix products are added",
            "Stored power does not preserve raw BF16 fallback, fractional observer direction or stochastic probabilities",
            "A power and validity flag require storage, producer work, causal range readiness and a read path",
            "Header/count uses existing compact codes but still requires a zero count and bound arithmetic",
            "Actual one-byte flags and hypothetical packed-bit flags are distinguished; no bank padding or cycle model",
        ],
    }
    totals, policies = defaultdict(int), {}
    path = args.output / "report.json"
    save_report(path, report)
    try:
        for entry in parent["calls"]:
            original, compact = decode_reference(
                arrays(args.evidence, entry), entry["shape"]
            )
            if array_identity(original) != entry["source_identity"]:
                raise ValueError("original source identity changed")
            power, header, exact = audited_powers(original, compact)
            filename = f'call{len(report["calls"]):04d}.npz'
            np.savez_compressed(
                args.output / filename,
                power=power.value,
                power_valid=power.valid,
                header=header.value,
                header_valid=header.valid,
                exact_diagnostic=exact,
            )
            row = {
                k: entry[k] for k in ("checkpoint_key", "step", "block", "operation")
            }
            row.update(
                source_identity=entry["source_identity"],
                arrays=filename,
                arrays_sha256=digest(args.output / filename),
                cells=exact.size,
                values=original.size,
                power_valid=int(power.valid.sum()),
                header_valid=int(header.valid.sum()),
                nonzero_tail_cells=int(np.count_nonzero(exact)),
                quantizer_only_bytes=entry["quantizer_only_bytes"],
                bf16_bytes=entry["bf16_bytes"],
                stored_power_bytes=entry["quantizer_only_bytes"]
                + power.value.nbytes
                + power.valid.nbytes,
                packed_flag_size_oracle_bytes=entry["quantizer_only_bytes"]
                + power.value.nbytes
                + (power.valid.size + 7) // 8,
                policies=[],
            )
            for fmt in report["settings"]["formats"]:
                for width in report["settings"]["widths"]:
                    row["policies"].extend(
                        source_screen(
                            original, compact, power, header, exact, fmt, width
                        )
                    )
            for field in (
                "cells",
                "values",
                "power_valid",
                "header_valid",
                "nonzero_tail_cells",
                "quantizer_only_bytes",
                "bf16_bytes",
                "stored_power_bytes",
                "packed_flag_size_oracle_bytes",
            ):
                totals[field] += row[field]
            for policy in row["policies"]:
                key = (policy["format"], policy["width"], policy["tolerance"])
                if key not in policies:
                    policies[key] = {
                        k: policy[k] for k in ("format", "width", "tolerance")
                    }
                for field, value in policy.items():
                    if field not in ("format", "width", "tolerance"):
                        policies[key][field] = policies[key].get(field, 0) + value
            report["calls"].append(row)
            report["totals"], report["policy_totals"] = dict(totals), list(
                policies.values()
            )
            if len(report["calls"]) % 24 == 0:
                save_report(path, report)
        report["status"] = "complete"
        save_report(path, report)
        print(report["totals"], flush=True)
    except Exception as error:
        report.update(status="failed", error=repr(error))
        save_report(path, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
