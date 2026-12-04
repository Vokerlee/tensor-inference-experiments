"""Audit integer tail summaries and directed grouping on preserved native rows.

Each cell stores uint16 units with an exponent from its existing maximum.
Only tail bounds and group alignment are exact-audited; source-budget screens
remain FP64 diagnostics, not a fully directed controller or model guarantee.
"""

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_ltx_source_storage import decode_reference
from bf16_integer_tail_statistics import FRACTION, combine, decode, encode, scaled_value
from experiment_evidence import complete_report, save_report, source_provenance
from positive_fp32 import Upper
from probe_ltx_tail_statistics import source_screen
from projection_probe_data import arrays
from rms_norm_audit import exact_squared_norm

MAIN = Path(__file__).resolve().parents[1]
VARIANTS = (0, 1, 2, 3, 7)


def audit_bounds(units, maxima, exact):
    cell_bound = decode(units, maxima)
    total, exponent = combine(units, maxima)
    group_bound = scaled_value(total, exponent)
    for cell in np.ndindex(cell_bound.shape):
        if Fraction(float(cell_bound[cell])) < exact[cell]:
            raise ValueError("integer cell bound underestimates exact tail")
    for row, column in np.ndindex(group_bound.shape):
        original = sum(exact[row, column * 8 : (column + 1) * 8])
        decoded = sum(
            Fraction(float(v)) for v in cell_bound[row, column * 8 : (column + 1) * 8]
        )
        if Fraction(float(group_bound[row, column])) < max(original, decoded):
            raise ValueError("directed group alignment underestimates tail bound")
    return cell_bound, group_bound


def screen_bounds(original, compact, exact, cell_bound, group_bound):
    # source_screen sums eight cell fields: place the already combined group
    # upper in one slot. This does not claim that slot is a per-cell bound.
    aligned = np.zeros_like(cell_bound)
    aligned[:, ::8] = group_bound
    valid = np.ones(cell_bound.shape, dtype=bool)
    rows = []
    for fmt in ("pot", "dyadic3", "linear"):
        for width in (4, 6, 8):
            for entry in source_screen(
                original,
                compact,
                Upper(aligned, valid),
                Upper(cell_bound, valid),
                exact.astype(np.float64),
                fmt,
                width,
            ):
                row = {}
                for key, value in entry.items():
                    key = key.replace("stored_power", "integer_aligned").replace(
                        "header_count", "decoded_cells"
                    )
                    row[key] = value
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
                "probe_ltx_integer_tail_statistics.py",
                "bf16_integer_tail_statistics.py",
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
            "mantissa_bits": list(VARIANTS),
            "fraction": FRACTION,
            "cell": 32,
            "receiving_cells": 8,
        },
        "calls": [],
        "policy_totals": [],
        "totals": {},
        "limitations": [
            "Same sampled native LTX rows on one input, not changed-model quality or physical energy",
            "Integer recipe uses a fixed square table, directed shifts and additions; no synthesized throughput or port cost",
            "Cell bounds and integer group alignment are exact-audited; the surrounding budget screen uses FP64 reductions",
            "Existing maxima provide exponents; no raw BF16 fallback, fractional direction or stochastic-probability preservation",
            "Current-cell range readiness, buffering, producer work, metadata and consumption costs remain necessary",
            "Directed group exponent alignment introduces additional conservatism",
        ],
    }
    totals, policies = defaultdict(int), {}
    target = args.output / "report.json"
    save_report(target, report)
    try:
        for entry in parent["calls"]:
            original, compact = decode_reference(
                arrays(args.evidence, entry), entry["shape"]
            )
            if array_identity(original) != entry["source_identity"]:
                raise ValueError("original native source changed")
            tail = (original - compact).reshape(len(original), -1, 32)
            exact = np.empty(tail.shape[:-1], dtype=object)
            for cell in np.ndindex(exact.shape):
                exact[cell] = exact_squared_norm(tail[cell])
            maxima = (
                ((original.view(np.uint32) >> 16) & 32767)
                .reshape(tail.shape)
                .max(-1)
                .astype(np.uint16)
            )
            row = {
                k: entry[k] for k in ("checkpoint_key", "operation", "step", "block")
            }
            row.update(source_identity=entry["source_identity"], variants=[])
            preserved = {}
            for bits in VARIANTS:
                units = encode(original, mantissa_bits=bits)
                cell_bound, group_bound = audit_bounds(units, maxima, exact)
                variant = {
                    "mantissa_bits": bits,
                    "max_units": int(units.max()),
                    "unit_identity": array_identity(units),
                    "statistic_bytes": units.nbytes,
                    "policies": screen_bounds(
                        original, compact, exact, cell_bound, group_bound
                    ),
                }
                preserved[f"units_m{bits}"] = units
                row["variants"].append(variant)
                for policy in variant["policies"]:
                    key = (bits, policy["format"], policy["width"], policy["tolerance"])
                    if key not in policies:
                        policies[key] = {
                            "mantissa_bits": bits,
                            **{k: policy[k] for k in ("format", "width", "tolerance")},
                        }
                    for field, value in policy.items():
                        if field not in ("format", "width", "tolerance"):
                            policies[key][field] = policies[key].get(field, 0) + value
            filename = f'call{len(report["calls"]):04d}.npz'
            np.savez_compressed(args.output / filename, **preserved)
            row.update(arrays=filename, arrays_sha256=digest(args.output / filename))
            for key, value in {
                "cells": exact.size,
                "source_values": original.size,
                "bf16_bytes": entry["bf16_bytes"],
                "compact_plus_statistic_bytes_per_variant": entry[
                    "quantizer_only_bytes"
                ]
                + exact.size * 2,
                "cell_bound_checks": exact.size * len(VARIANTS),
                "group_alignment_checks": exact.size // 8 * len(VARIANTS),
            }.items():
                totals[key] += value
            report["calls"].append(row)
            report["totals"], report["policy_totals"] = dict(totals), list(
                policies.values()
            )
            if len(report["calls"]) % 24 == 0:
                save_report(target, report)
        report["status"] = "complete"
        save_report(target, report)
        print(report["totals"], flush=True)
    except Exception as error:
        report.update(status="failed", error=repr(error))
        save_report(target, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
