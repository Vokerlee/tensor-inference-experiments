"""Characterize coding on head-concatenated native V, not an actual array trace.

This matrix is a generic activation-data probe. It is not asserted to be the
input of an existing downstream linear operator or the hardware's issue order.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from arithmetic_polarity import MODES, encode_stream
from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--array-root", type=Path, default=ROOT)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "arithmetic_polarity.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    parent = json.loads(args.parent.read_text())
    if parent["status"] != "complete":
        raise ValueError("a complete native V capture is required")
    records, stored = [], {}
    array_root = args.array_root.resolve()
    for run in parent["runs"]:
        path = (array_root / run["arrays"]).resolve()
        path.relative_to(array_root)
        if digest(path) != run["arrays_sha256"]:
            raise ValueError("parent array digest changed")
        with np.load(path, allow_pickle=False) as arrays:
            for call in sorted({record["call"] for record in run["records"]}):
                entries = sorted(
                    (row for row in run["records"] if row["call"] == call),
                    key=lambda row: row["head"],
                )
                value = np.concatenate(
                    [arrays[row["prefix"] + "-v"] for row in entries], axis=1
                ).astype(np.float64)
                for start in range(0, value.shape[1], 256):
                    current = value[:, start : start + 256]
                    maximum = np.max(np.abs(current), axis=1, keepdims=True)
                    scale = np.where(maximum > 0, maximum / 127, 1)
                    codes = np.rint(current / scale).astype(np.int16)
                    codes = np.pad(codes, ((0, 0), (0, 256 - current.shape[1])))
                    prefix = f"r{run['image_size']}-c{call}-k{start}"
                    policies = {}
                    for mode in MODES:
                        encoded, flags, counts = encode_stream(codes, mode)
                        stored[prefix + "-" + mode + "-flags"] = flags
                        policies[mode] = counts
                    records.append(
                        dict(
                            image_size=run["image_size"],
                            call=call,
                            k_start=start,
                            logical_k=current.shape[1],
                            rows=len(codes),
                            source_zero_codes=int(np.sum(codes == 0)),
                            flag_prefix=prefix,
                            policies=policies,
                        )
                    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "flags.npz"
    np.savez_compressed(path, **stored)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parent_report_sha256=digest(args.parent),
            parent_array_digests=[row["arrays_sha256"] for row in parent["runs"]],
            arrays=str(path.relative_to(ROOT)),
            arrays_sha256=digest(path),
            records=records,
            limitations=[
                "Cold independent K256-byte streams of head-concatenated V, not observed array scheduling",
                "Includes padded zeros and tag transitions, not encoder/array/output energy",
                "Negation preserves zero; complement/BIC can remove or create zero operands",
                "Per-byte BIC needs lane decoders; one whole-vector output correction cannot replace them",
                "Whole-vector integer correction needs prepared weight sums and output operations",
                "Native network inputs/dataflow and packed memory transfers are not changed",
                "One reused image, no new model, quality or novelty claim",
            ],
        ),
    )
    print(len(records), "streams, all polarity flags retained", flush=True)


if __name__ == "__main__":
    main()
