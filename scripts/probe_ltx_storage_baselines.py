"""Compare lossless source formats on preserved native rows, without a model.

Actual exponent-window arrays and an independent byte decoder are checked for
five cell sizes. Rank costs are independently counted from original BF16 bits.
Mixed-format minima are explicitly storage oracles, not an implemented layout.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_ltx_source_storage import decode_reference
from bf16_exponent_storage import GROUPS, encode
from experiment_evidence import complete_report, save_report, source_provenance
from projection_probe_data import arrays

MAIN = Path(__file__).resolve().parents[1]


def reference_words(packed):
    """Independent 3-byte/two-code extraction; no bit-unpacking decoder."""
    octets = packed.payload.reshape(*packed.maxima.shape, -1, 3).astype(np.uint16)
    first = octets[..., 0] | ((octets[..., 1] & 15) << 8)
    second = (octets[..., 1] >> 4) | (octets[..., 2] << 4)
    code = np.stack((first, second), axis=-1).reshape(
        *packed.maxima.shape, packed.group
    )
    category = code >> 8
    exponent = np.where(category < 14, (packed.maxima[..., None] >> 7) - category, 0)
    escaped = category == 15
    counts = escaped.sum(-1, dtype=np.uint64).ravel()
    offsets = np.r_[np.uint64(0), np.cumsum(counts)]
    if not np.array_equal(offsets, packed.offsets):
        raise ValueError("exponent tail offsets changed")
    exponent[escaped] = packed.tails
    words = (code & 127) | (((code >> 7) & 1) << 15) | (exponent << 7)
    return words.reshape(packed.shape).astype(np.uint16)


def storage_counts(raw, group):
    """Direct native-bit counts, not a call to either candidate encoder."""
    cell = raw.reshape(len(raw), -1, group)
    magnitude = cell & 32767
    maximum = magnitude.max(-1)
    base = np.maximum(maximum.astype(np.int32) - 1023, 0)
    rank_tail = np.sum((magnitude <= base[..., None]) & (cell != 0), axis=-1)
    exponent = (cell >> 7) & 255
    exp_tail = np.sum(
        (exponent > 0) & (((maximum[..., None] >> 7) - exponent) >= 14), axis=-1
    )
    rank_body = 11 * group // 8 + 2 * rank_tail
    exp_body = 12 * group // 8 + exp_tail
    # One uint32 offset per cell and a terminal; one exact BF16 maximum.
    metadata = 6 * maximum.size + 4
    # A hypothetical combined per-cell body needs at least a mode bit.
    mode_bytes = (maximum.size + 7) // 8
    return {
        "source_values": int(raw.size),
        "cells": int(maximum.size),
        "bf16_bytes": int(raw.nbytes),
        "rank_tail_values": int(rank_tail.sum()),
        "exponent_tail_values": int(exp_tail.sum()),
        "rank_bytes": int(rank_body.sum() + metadata),
        "exponent_bytes": int(exp_body.sum() + metadata),
        "exponent_cells_expanding": int(np.count_nonzero(exp_body + 6 > 2 * group)),
        "rank_cells_expanding": int(np.count_nonzero(rank_body + 6 > 2 * group)),
        "mixed_rank_exponent_oracle_bytes": int(
            np.minimum(rank_body, exp_body).sum() + metadata + mode_bytes
        ),
        "exponent_lower_body_cells": int(np.count_nonzero(exp_body < rank_body)),
    }


def run(args):
    parent = complete_report(args.evidence)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        **source_provenance(
            MAIN,
            (
                "probe_ltx_storage_baselines.py",
                "bf16_exponent_storage.py",
                "bf16_quantizer_storage.py",
                "audit_ltx_source_storage.py",
                "experiment_evidence.py",
                "array_evidence_audit.py",
                "projection_probe_data.py",
            ),
        ),
        "parent_report_sha256": digest(args.evidence / "report.json"),
        "groups": list(GROUPS),
        "calls": [],
        "totals_by_group": {},
        "totals_by_operation_group": {},
        "limitations": [
            "Same sampled source rows from one native LTX trajectory, not new inference or a quality population",
            "Exponent arrays are actually packed and independently decoded; rank sizes are independently derived counts",
            "Mixed-format storage is an oracle requiring a new shared indexed body reader; no mixed codec is implemented",
            "Whole cells, exact maxima, uint32 offsets, terminal offsets and packed oracle tags are counted",
            "No bank transactions, padding, mode-switch, decode latency, codec energy or full-system benefit measured",
            "Cells differ in random-access granularity and cannot be substituted in a fixed consumer contract for free",
            "Shared-bias and escape coding are established baseline components, not a new codec claim",
        ],
    }
    totals = defaultdict(lambda: defaultdict(int))
    operation_totals = defaultdict(lambda: defaultdict(int))
    path = args.output / "report.json"
    save_report(path, report)
    try:
        for entry in parent["calls"]:
            original, _ = decode_reference(arrays(args.evidence, entry), entry["shape"])
            if array_identity(original) != entry["source_identity"]:
                raise ValueError("source identity changed")
            raw = (original.view(np.uint32) >> 16).astype(np.uint16)
            row = {
                k: entry[k] for k in ("checkpoint_key", "step", "block", "operation")
            }
            row.update(source_identity=entry["source_identity"], groups=[])
            for group in GROUPS:
                packed = encode(original, group=group)
                if reference_words(packed).tobytes() != raw.tobytes():
                    raise ValueError("independent exponent decode differs from source")
                counts = storage_counts(raw, group)
                if counts["exponent_bytes"] != packed.payload_bytes:
                    raise ValueError(
                        "direct exponent-byte count differs from actual arrays"
                    )
                if counts["exponent_tail_values"] != len(packed.tails):
                    raise ValueError("direct escape count differs from actual array")
                row["groups"].append(
                    {
                        "group": group,
                        **counts,
                        "array_identities": {
                            key: array_identity(getattr(packed, key))
                            for key in ("payload", "maxima", "offsets", "tails")
                        },
                    }
                )
                for key, value in counts.items():
                    totals[str(group)][key] += value
                    operation_totals[f'{entry["operation"]}/g{group}'][key] += value
            report["calls"].append(row)
            report["totals_by_group"] = dict(totals)
            report["totals_by_operation_group"] = dict(operation_totals)
            save_report(path, report)
        report["status"] = "complete"
        save_report(path, report)
        print(report["totals_by_group"], flush=True)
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
