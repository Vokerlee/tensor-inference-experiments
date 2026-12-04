"""Check causal range joining on existing native operands and count source live sets.

This changes source representation, not the network algorithm. Queries are
compared to independent direct FP64 rounding of original FP32 values. Native
operands do not establish changed-trajectory task quality or physical energy.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np
import torch

from array_evidence_audit import array_identity, digest
from continuation_codec import encode, quantize
from experiment_evidence import save_report, source_provenance
from producer_range_join import join_panels
from producer_range_lifetime import Geometry, deferred_carrier, eager_source
from shared_zero_cohorts import quantize as direct


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "probe_grn_producer_ranges.py",
    "producer_range_join.py",
    "producer_range_lifetime.py",
    "continuation_codec.py",
    "range_class_headers.py",
    "winograd_input_encoding.py",
    "shared_zero_cohorts.py",
    "experiment_evidence.py",
    "array_evidence_audit.py",
)


def compare(values, bits):
    """Retain per-row differences, histograms and exact receiver exponent arrays."""
    if values.dtype != np.float32 or values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("finite FP32 rows-by-channels required")
    m, c = values.shape
    x = torch.from_numpy(values)
    groups = list(
        join_panels(
            (x[:, start : start + 128] for start in range(0, c, 128)),
            rows=m,
            channels=c,
            bits=bits,
        )
    )
    codes = torch.cat([group.codes for group in groups], dim=-1).numpy()
    exponent = torch.cat([group.exponents for group in groups], dim=-1).numpy()
    padded = np.pad(values, ((0, 0), (0, (-c) % 256)))
    expected, expected_exp = direct(padded, bits)
    np.testing.assert_array_equal(codes, expected)
    np.testing.assert_array_equal(exponent, expected_exp)
    # Controls intentionally drop information or first round the FP32 source toBF16.
    controls = {}
    # Whole source padding supplies the same final logical receiver tail.
    xx = torch.nn.functional.pad(x, (0, (-c) % 256))
    for name, source in (
        (
            "plain8_without_continuation",
            encode(xx, group=128, header_format="fp32", with_continuation=False),
        ),
        ("bf16_cast_continuation", encode(xx.bfloat16(), group=128)),
    ):
        q, e = quantize(source, bits)
        delta = q.numpy() != expected
        controls[name] = dict(
            changed_codes=int(delta.sum()),
            changed_exponents=int(np.count_nonzero(e.numpy() != expected_exp)),
            code_identity=array_identity(q.numpy()),
        )
        controls[name]["changed_by_row"] = delta.sum(axis=-1, dtype=np.int64)
    arrays = dict(exponents=exponent.astype(np.int16))
    for name, result in controls.items():
        arrays[name + "-changed_by_row"] = result.pop("changed_by_row")
    return (
        dict(
            bits=bits,
            direct_codes_equal=True,
            direct_exponents_equal=True,
            source_identity=array_identity(values),
            code_identity=array_identity(codes),
            exponent_identity=array_identity(exponent.astype(np.int16)),
            code_histogram=np.bincount(
                codes.astype(np.int16).ravel() + 128, minlength=256
            ).tolist(),
            producer_carrier_bytes=sum(group.source_carrier_bytes for group in groups),
            final_valid_byte_slot_bytes=sum(
                group.valid_byte_slot_output_bytes for group in groups
            ),
            controls=controls,
        ),
        arrays,
    )


def run(args):
    provenance = source_provenance(ROOT, SOURCES)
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
        framework=dict(torch=torch.__version__, numpy=np.__version__),
        calls=[],
        limitations=[
            "Native local operands only; exact code queries do not establish changed-network accuracy",
            "One arrival per abstract step is an ordering contract, not a target cycle",
            "Source-only live sets exclude original norm state, producer operands, RHS, alignment, ports and energy",
            "Carrier eager service requires an additional fine encoder; equality of service counts is not equality of cost",
            "Row tiling repeats producer panel visits; actual weight retention/reload depends on the surrounding schedule",
            "BF16 cast and missing-side controls may change group ranges as well as rounded codes",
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
            m, c = values.shape
            geometry = Geometry(m, c)
            queries, arrays = [], {}
            for bits in (2, 4, 6, 8):
                checked, trace = compare(values, bits)
                queries.append(checked)
                arrays.update(
                    {f"b{bits}-{name}": value for name, value in trace.items()}
                )
            target = args.output / f"call{index:02d}.npz"
            np.savez_compressed(target, **arrays)
            schedules = [
                eager_source(
                    geometry, row_tile=tile, service_vectors=lanes, carrier=carrier
                )
                for tile in sorted({1, min(32, m), m})
                for lanes in (1, 2)
                for carrier in (False, True)
            ]
            report["calls"].append(
                dict(
                    layer=row["layer"],
                    shape=row["shape"],
                    source_identity=row["source_identity"],
                    queries=queries,
                    schedules=schedules,
                    deferred=deferred_carrier(geometry),
                    arrays=str(target.relative_to(ROOT)),
                    arrays_sha256=digest(target),
                )
            )
            save_report(args.output / "report.json", report)
            print(row["layer"], m, c, "all direct queries exact", flush=True)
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args)


if __name__ == "__main__":
    main()
