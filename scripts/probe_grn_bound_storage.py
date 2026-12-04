"""Check bound-derived sign storage on actual current source codes.

The caller supplies a lower-bound contract, validated on these inputs only.
This does not prove that every implementation of a named activation satisfies
that contract. Source codes and scales are kept exactly; task quality remains
that of the chosen b-bit quantizer, not native FP32 quality.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from bounded_code_storage import pack, widths
from experiment_evidence import save_report, source_provenance
from shared_zero_cohorts import quantize
from source_storage_counts import fine8_counts


ROOT = Path(__file__).resolve().parents[1]


def check(values, bits, lower_bound):
    m, c = values.shape
    if lower_bound is not None and np.min(values) < np.float32(lower_bound):
        raise ValueError("captured source violates the declared lower bound")
    padded = np.pad(values, ((0, 0), (0, (-c) % 256)))
    direct, exponent = quantize(padded, bits)
    codes = direct[:, :c].copy()
    encoded = pack(codes, exponent, bits=bits, lower_bound=lower_bound)
    restored = encoded.codes()
    assert restored.tobytes() == codes.tobytes()
    width = widths(exponent, bits, lower_bound)
    grouped = direct.reshape(m, -1, 256)
    minima = grouped.min(-1)
    maxima = grouped.max(-1)
    counts = np.minimum(256, c - np.arange(exponent.shape[-1]) * 256)
    controls = fine8_counts(grouped, c)
    # Existing count-only controls use4B scales; substitute this same INT16 grid.
    replaced = controls["scale_bytes"] - exponent.nbytes
    controls["signed_width32_bytes"] -= replaced
    controls["base_delta32_bytes"] -= replaced
    controls["scale_bytes"] = exponent.nbytes
    controls.pop("fine8_code_and_scale_bytes")
    return dict(
        bits=bits,
        codes_byte_identical=True,
        code_identity=array_identity(codes),
        original_valid_values=m * c,
        narrowed_groups=int(np.count_nonzero(width < bits)),
        groups=width.size,
        narrowed_valid_values=int(((width < bits) * counts).sum()),
        oracle_nonnegative_groups=int(np.count_nonzero(minima >= 0)),
        bare_signed_code_and_scale_bytes=m * c * bits // 8 + exponent.nbytes,
        bounded_payload_and_metadata_bytes=encoded.payload_bytes,
        plane_directory_bytes=encoded.plane_offsets.nbytes,
        policy_bound_bytes=5 if lower_bound is not None else 1,
        count_only_code_controls=controls,
    ), dict(
        payload=encoded.payload,
        exponents=encoded.exponents,
        plane_offsets=encoded.plane_offsets,
        diagnostic_widths=width,
        diagnostic_code_minimum=minima,
        diagnostic_code_maximum=maxima,
    )


def run(args):
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "bounded_code_storage.py",
            "producer_affine_quant.py",
            "shared_zero_cohorts.py",
            "source_storage_counts.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    parent = json.loads(args.capture.read_text())
    assert (
        parent["status"] == "complete"
        and parent["native_hooked_unhooked_byte_identical"]
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        parent=dict(
            report=str(args.capture.resolve().relative_to(ROOT)),
            sha256=digest(args.capture),
        ),
        declared_lower_bound=float(np.float32(args.lower_bound)),
        calls=[],
        limitations=[
            "Finite captured-source bound checks do not prove a global functional or hardware approximation bound",
            "No new b-bit quantization accuracy; the exact transformation keeps the chosen source codes",
            "Scale headers imply payload widths; group-plane cursors do not provide free random row access",
            "Payload bytes exclude burst alignment, causal scale queues, ports and target energy",
            "Narrow unsigned storage zero-extends to INT8; native signed low-bit matrix acceleration is not assumed",
            "Signed-width/base-delta alternatives are count-only sequential controls, not timed implementations",
        ],
    )
    save_report(args.output / "report.json", report)
    try:
        for index, row in enumerate(parent["calls"]):
            path = ROOT / row["arrays"]
            assert digest(path) == row["arrays_sha256"]
            with np.load(path, allow_pickle=False) as data:
                original = data["source"].copy()
            assert array_identity(original) == row["source_identity"]
            values = original.reshape(-1, original.shape[-1])
            cases = []
            for bits in args.bits:
                checked, arrays = check(values, bits, args.lower_bound)
                target = args.output / f"call{index:02d}-b{bits}.npz"
                np.savez_compressed(target, **arrays)
                cases.append(
                    dict(
                        **checked,
                        arrays=str(target.relative_to(ROOT)),
                        arrays_sha256=digest(target),
                    )
                )
            report["calls"].append(
                dict(
                    layer=row["layer"],
                    shape=row["shape"],
                    actual_minimum=float(values.min()),
                    source_identity=row["source_identity"],
                    cases=cases,
                )
            )
            save_report(args.output / "report.json", report)
            print(row["layer"], "exact header-derived widths checked", flush=True)
        report.update(
            status="complete",
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        save_report(args.output / "report.json", report)
    except Exception as error:
        report.update(status="failed", failure=repr(error))
        save_report(args.output / "report.json", report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--lower-bound", type=float, required=True)
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 5, 6, 8])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.bits)) != len(args.bits) or not all(2 <= b <= 8 for b in args.bits):
        parser.error("unique source widths in2..8 required")
    run(args)


if __name__ == "__main__":
    main()
