"""Direct linear query preservation versus cheaper fine-only requantization.

Replays saved native sources without a model or receiving matrix product.
Exact packed-query identity is distinct from practical benefit over a cheaper
requantizer: both code differences and source-error changes are recorded.
"""

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from audit_ltx_source_storage import decode_reference, step_for
from experiment_evidence import complete_report, save_report, source_provenance
from linear_pair_audit import certificate, nearest_even, reference_codes
from linear_pair_storage import decode, encode
from projection_probe_data import arrays

MAIN = Path(__file__).resolve().parents[1]


def naive_rom(width):
    limit = 2 ** (width - 1) - 1
    return np.array(
        [nearest_even(Fraction(q * limit, 127)) for q in range(-127, 128)],
        dtype=np.int8,
    )


def measured_query(native, width):
    packed = encode(native, group=256, coarse_width=width)
    saved = {"payload": packed.payload, "maxima": packed.maxima}
    independent = reference_codes(saved, native.shape, 256, width)
    cells = native.reshape(len(native), -1, 256)
    maximum = np.max(np.abs(cells), axis=-1)
    direct_codes = {}
    for query in (width, 8):
        steps = np.array(
            [step_for(float(v), "linear", query) for v in maximum.ravel()],
            dtype=np.float32,
        ).reshape(maximum.shape)
        expected = (
            np.rint(cells / steps[..., None]).astype(np.int8).reshape(native.shape)
        )
        for actual, scale in (decode(packed, width=query), independent[query]):
            if (
                actual.tobytes() != expected.tobytes()
                or scale.tobytes() != steps.tobytes()
            ):
                raise ValueError("packed query differs from direct native RNE")
        direct_codes[query] = (expected, steps)
    fine, s8 = direct_codes[8]
    coarse, sb = direct_codes[width]
    static = naive_rom(width)[fine.astype(np.int16) + 127]
    # A stronger fine-only baseline retains the same current maximum and
    # requantizes the FP32 reconstructed fine source using the coarse scale.
    reconstructed = np.multiply(
        fine.reshape(cells.shape).astype(np.float32), s8[..., None], dtype=np.float32
    )
    floating = (
        np.rint(np.divide(reconstructed, sb[..., None], dtype=np.float32))
        .astype(np.int8)
        .reshape(native.shape)
    )
    if np.any(np.abs(floating.astype(np.int16)) > 2 ** (width - 1) - 1):
        raise ValueError("fine-only requantizer exceeded the declared range")
    scale = np.repeat(sb, 256, axis=1).astype(np.float64)
    original = native.astype(np.float64)
    direct_error = np.sum(
        (coarse.astype(np.float64) * scale - original) ** 2, dtype=np.float64
    )
    row = {
        "coarse_width": width,
        "source_values": native.size,
        "bf16_bytes": native.size * 2,
        "packed_pair_bytes": packed.payload_bytes,
        "fine_only_bytes": native.size + packed.maxima.nbytes,
        "bf16_header_bytes": packed.maxima.nbytes,
        "fine_codes_identity": array_identity(fine),
        "coarse_codes_identity": array_identity(coarse),
        "payload_identity": array_identity(packed.payload),
        "maximum_identity": array_identity(packed.maxima),
        "fine_scale_identity": array_identity(s8),
        "coarse_scale_identity": array_identity(sb),
        "direct_source_squared_error": float(direct_error),
        "baselines": {},
    }
    for name, candidate in (("static_rom", static), ("fp32_reconstructed", floating)):
        source_error = np.sum(
            (candidate.astype(np.float64) * scale - original) ** 2, dtype=np.float64
        )
        row["baselines"][name] = {
            "codes_identity": array_identity(candidate),
            "changed_codes": int(np.count_nonzero(candidate != coarse)),
            "source_squared_error": float(source_error),
            "added_source_squared_error": float(source_error - direct_error),
        }
    return row


def run(args):
    parent = complete_report(args.evidence)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "running",
        "scope": __doc__,
        **source_provenance(
            MAIN,
            (
                "probe_ltx_linear_pair_storage.py",
                "linear_pair_storage.py",
                "linear_pair_audit.py",
                "audit_ltx_source_storage.py",
                "array_evidence_audit.py",
                "experiment_evidence.py",
                "projection_probe_data.py",
            ),
        ),
        "parent_report_sha256": digest(args.evidence / "report.json"),
        "certificates": [certificate(width) for width in range(2, 8)],
        "calls": [],
        "totals_by_width": {},
        "limitations": [
            "One native LTX trajectory and sampled source rows; no changed-model quality or energy result",
            "Same maximum and exactly one declared coarse width; arbitrary future regrouping is not preserved",
            "Raw BF16 fallback, stochastic rounding, prequantization transforms and arbitrary other readers need separate storage",
            "Producer computes both direct quantizers after range readiness; table reads, buffering and parsing are not free",
            "Static-ROM and FP32-reconstructed fine-only baselines are cheaper storage alternatives; code identity alone is not a benefit claim",
            "FP64 source errors use real code-times-scale reconstruction, without BF16 store or receiving matrix arithmetic",
            "Logical packed bytes include exact maximum headers; no bank padding, burst cost, latency or physical energy is measured",
            "Appended rounding information, nested integer codes and residual bits have established precedents",
        ],
    }
    totals = defaultdict(lambda: defaultdict(int))
    target = args.output / "report.json"
    save_report(target, report)
    try:
        for entry in parent["calls"]:
            native, _ = decode_reference(arrays(args.evidence, entry), entry["shape"])
            if array_identity(native) != entry["source_identity"]:
                raise ValueError("source identity changed")
            row = {
                k: entry[k] for k in ("checkpoint_key", "operation", "step", "block")
            }
            row.update(source_identity=entry["source_identity"], pairs=[])
            for width in range(2, 8):
                query = measured_query(native, width)
                row["pairs"].append(query)
                total = totals[str(width)]
                for key in (
                    "source_values",
                    "bf16_bytes",
                    "packed_pair_bytes",
                    "fine_only_bytes",
                    "bf16_header_bytes",
                    "direct_source_squared_error",
                ):
                    total[key] += query[key]
                for name, baseline in query["baselines"].items():
                    for field in (
                        "changed_codes",
                        "source_squared_error",
                        "added_source_squared_error",
                    ):
                        total[name + "_" + field] += baseline[field]
            report["calls"].append(row)
            report["totals_by_width"] = dict(totals)
            if len(report["calls"]) % 24 == 0:
                save_report(target, report)
        report["status"] = "complete"
        save_report(target, report)
        print(report["totals_by_width"], flush=True)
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
