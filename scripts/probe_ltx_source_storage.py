"""Measure packed source storage on saved native LTX rows, without a model run.

Checks containing integer RNE grids, exact optional BF16 tails and fractional
observer differences. One native trajectory is not a population/task benchmark.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from bf16_quantizer_storage import decode, encode
from block_scale_formats import scales
from experiment_evidence import save_report, source_provenance
from projection_observer_evidence import native_inputs
from projection_probe_data import arrays

MAIN = Path(__file__).resolve().parents[1]
FORMATS = ("pot", "dyadic3", "linear")
WIDTHS = tuple(range(2, 9))


def policy_rows(original, restored, fmt, width):
    groups = original.reshape(len(original), -1, 256)
    changed = restored.reshape(groups.shape)
    maximum = np.max(np.abs(groups), axis=-1)
    step = scales(torch.from_numpy(maximum), fmt, limit=2 ** (width - 1) - 1).numpy()
    native_normalized = np.divide(groups, step[..., None], dtype=np.float32)
    later_normalized = np.divide(changed, step[..., None], dtype=np.float32)
    q = np.rint(native_normalized).astype(np.int8)
    later = np.rint(later_normalized).astype(np.int8)
    if q.tobytes() != later.tobytes():
        raise ValueError("containing RNE result changed after source compression")
    old_e7 = np.rint((q.astype(np.float32) - native_normalized) * 128).astype(np.int8)
    new_e7 = np.rint((later.astype(np.float32) - later_normalized) * 128).astype(
        np.int8
    )
    return {
        "format": fmt,
        "width": width,
        "scales_identity": array_identity(step),
        "codes_identity": array_identity(q),
        "codes_checked": int(q.size),
        "fractional_observer_changed_values": int(np.count_nonzero(old_e7 != new_e7)),
        "fractional_observer_changed_groups": int(
            np.count_nonzero(np.any(old_e7 != new_e7, axis=-1))
        ),
    }


def run(args):
    torch.set_num_threads(1)
    capture, _ = native_inputs(args.capture, args.probe, args.probe_audit)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        **source_provenance(
            MAIN,
            (
                "probe_ltx_source_storage.py",
                "bf16_quantizer_storage.py",
                "block_scale_formats.py",
                "projection_observer_evidence.py",
                "projection_probe_data.py",
                "array_evidence_audit.py",
                "experiment_evidence.py",
            ),
        ),
        "capture_report_sha256": digest(args.capture / "report.json"),
        "probe_report_sha256": digest(args.probe / "report.json"),
        "probe_audit_sha256": digest(args.probe_audit / "report.json"),
        "settings": {
            "source_cell": 32,
            "receiving_group": 256,
            "widths": list(WIDTHS),
            "formats": list(FORMATS),
        },
        "calls": [],
        "totals": {
            key: 0
            for key in (
                "source_values",
                "bf16_bytes",
                "quantizer_only_bytes",
                "lossless_bytes",
                "escaped_values",
                "cells",
                "cells_lossless_exceeds_raw",
                "rne_codes_checked",
                "fractional_observer_changed_values",
                "fractional_observer_changed_groups",
            )
        },
        "limitations": [
            "Saved sampled native rows on one input, not a complete changed model or task-quality result",
            "Quantizer-only mode does not preserve raw BF16 fallback, stochastic rounding or fractional observers",
            "No reordering with Winograd or another transform is permitted by the integer-code equivalence",
            "Cells must be complete at consumers and target scales must contain the original range",
            "Lossless mode preserves BF16 with an explicit tail arena and uint32 cell offsets",
            "Actual packed NumPy container bytes are measured; ports, burst padding, metadata latency and device energy are not",
            "No codec novelty or hardware throughput claim; compare established shared-bias/base-delta and lossless codecs",
        ],
    }
    target = args.output / "report.json"
    save_report(target, report)
    try:
        for entry in capture["calls"]:
            native = arrays(args.capture, entry)["source_rows"]
            quant = encode(native)
            restored = decode(quant)
            exact = encode(native, lossless=True)
            if decode(exact).tobytes() != native.tobytes():
                raise ValueError("lossless BF16 restoration failed")
            filename = f"call{len(report['calls']):04d}.npz"
            np.savez_compressed(
                args.output / filename,
                payload=exact.payload,
                maxima=exact.maxima,
                tail_offsets=exact.tail_offsets,
                tails=exact.tails,
            )
            counts = np.diff(exact.tail_offsets).reshape(exact.maxima.shape)
            row = {
                k: entry[k] for k in ("checkpoint_key", "step", "block", "operation")
            }
            row.update(
                source_identity=array_identity(native),
                arrays=filename,
                arrays_sha256=digest(args.output / filename),
                shape=list(exact.shape),
                source_values=native.size,
                bf16_bytes=native.size * 2,
                quantizer_only_bytes=quant.payload_bytes,
                lossless_bytes=exact.payload_bytes,
                escaped_values=len(exact.tails),
                cells=exact.maxima.size,
                cells_lossless_exceeds_raw=int(np.count_nonzero(50 + 2 * counts > 64)),
                policies=[
                    policy_rows(native, restored, fmt, width)
                    for fmt in FORMATS
                    for width in WIDTHS
                ],
            )
            row["rne_codes_checked"] = sum(v["codes_checked"] for v in row["policies"])
            for field in (
                "fractional_observer_changed_values",
                "fractional_observer_changed_groups",
            ):
                row[field] = sum(v[field] for v in row["policies"])
            for key in report["totals"]:
                report["totals"][key] += row[key]
            report["calls"].append(row)
            save_report(target, report)
        report["status"] = "complete"
        save_report(target, report)
        print(
            json.dumps(
                {"calls": len(report["calls"]), "totals": report["totals"]}, indent=2
            )
        )
    except Exception as error:
        report.update(status="failed", error=repr(error))
        save_report(target, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "probe", "probe-audit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
