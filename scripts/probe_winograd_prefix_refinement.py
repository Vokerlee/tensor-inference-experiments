"""Exact prefix-query and backing-transaction screen on native SANA windows.

Original BF16 backing remains resident. NHWC/NCHW addresses use actual captured
positions; ideal unique-cache byte counts omit tags/layout and are lower bounds.
No target cycles, energy, new quality result or hardware novelty is asserted.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import array_identity, digest
from bf16_quantizer_storage import encode as lossless_encode
from experiment_evidence import save_report, source_provenance
from winograd_prefix_refinement import MODES, certify, interval_f2, make, query


ROOT = Path(__file__).resolve().parents[1]


def addresses(operator, selected, layout):
    batch, channels, height, width = operator["input_shape"]
    assert operator["output_shape"][2:] == [height, width]
    columns, rows = (width + 3) // 4, (height + 3) // 4
    b = selected // (rows * columns)
    yy = (selected // columns) % rows * 4 - 1
    xx = selected % columns * 4 - 1
    yy = yy[:, None, None] + np.arange(6)[None, :, None]
    xx = xx[:, None, None] + np.arange(6)[None, None, :]
    valid = (yy >= 0) & (yy < height) & (xx >= 0) & (xx < width)
    assert np.all((b >= 0) & (b < batch)) and channels % 32 == 0
    pixel = (b[:, None, None] * height + yy) * width + xx
    cells = pixel[..., None] * (channels // 32) + np.arange(channels // 32)
    cells = np.where(valid[..., None], cells, -1)
    if layout == "nhwc":
        words = pixel[..., None] * channels + np.arange(channels)
    elif layout == "nchw":
        words = (
            (b[:, None, None, None] * channels + np.arange(channels)) * height
            + yy[..., None]
        ) * width + xx[..., None]
    else:
        raise ValueError("unknown backing layout")
    return np.where(valid[..., None], words, -1).astype(np.int64), cells


def observer_view(point):
    """Saved paired-observer rows are tile-major, then region-major."""
    return point.transpose(2, 1, 0, 3).reshape(16, -1, point.shape[-1])


def probe(patches, operator, indices, saved_source=None):
    raw = patches.transpose(0, 2, 3, 1).copy()
    point, _ = interval_f2(raw, raw)
    exact = certify(point, point, fractional=True)
    numeric_match = None
    if saved_source is not None:
        actual = observer_view(point)
        assert np.array_equal(actual, saved_source)
        numeric_match = actual.tobytes() == saved_source.tobytes()
    packed = lossless_encode(raw.reshape(-1, raw.shape[-1]), lossless=True)
    maps = {
        layout: addresses(operator, indices, layout)[0] for layout in ("nhwc", "nchw")
    }
    _, cells = addresses(operator, indices, "nhwc")
    cell_count = len(np.unique(cells[cells >= 0]))
    evidence, rows = {}, []
    for mode in MODES:
        prefix = make(patches, mode)
        evidence.setdefault("payload", prefix.payload)
        evidence.setdefault("maxima", prefix.maxima)
        evidence[mode + "-tail_bounds"] = prefix.tail_bounds
        for fractional in (False, True):
            name = mode + ("-q8-e7" if fractional else "-q8")
            for layout, mapping in maps.items():
                for transaction in (2, 32, 64):
                    result = query(
                        prefix,
                        lambda ix: raw.ravel()[ix],
                        transaction_bytes=transaction,
                        fractional=fractional,
                        word_addresses=mapping,
                    )
                    for field in (
                        "codes",
                        "exponent",
                        *(["fractional"] if fractional else []),
                    ):
                        assert result[field].tobytes() == exact[field].tobytes()
                    needed = result["required_source_values"]
                    fetched = result["fetched_source_indices"]
                    tag = name + "-" + layout + "-" + str(transaction)
                    evidence[tag + "-needed"] = np.packbits(needed, bitorder="little")
                    evidence[tag + "-fetched"] = np.packbits(
                        np.isin(np.arange(raw.size), fetched), bitorder="little"
                    )
                    unique_prefix = cell_count * (46 + 2 * MODES.index(mode)) + 1
                    unique_raw = cell_count * 64
                    saving = 2 * (unique_raw - unique_prefix)
                    repair = result["backing_transaction_bytes"]
                    replay = int(len(fetched) > 0)
                    rows.append(
                        dict(
                            mode=mode,
                            fractional_observer=fractional,
                            layout=layout,
                            transaction_bytes=transaction,
                            source_values=raw.size,
                            packed_prefix_local_bytes=prefix.payload_bytes,
                            hypothetical_unique_prefix_local_bytes_without_tags=unique_prefix,
                            unique_valid_bf16_bytes=unique_raw,
                            required_source_values=int(needed.sum()),
                            unique_required_backing_values=len(
                                np.unique(mapping[needed])
                            ),
                            backing_transactions=result["backing_transactions"],
                            backing_refinement_bytes=repair,
                            initial_ambiguous_values=int(result["initial_bad"].sum()),
                            initial_unstable_headers=int(
                                (~result["initial_header_stable"]).sum()
                            ),
                            queried_code_values=int(result["codes"].size),
                            valid_target_values=point.size,
                            independent_endpoint_scalar_additions=2
                            * 128
                            * len(raw)
                            * raw.shape[-1]
                            * (1 + replay),
                            strong_shared_raw_f2_scalar_additions=112
                            * len(raw)
                            * raw.shape[-1],
                            endpoint_quantizer_normalizations=2
                            * result["codes"].size
                            * (1 + replay),
                            post_refinement_replay=bool(replay),
                            optimistic_local_read_write_byte_saving=saving,
                            backing_to_local_energy_per_byte_break_even_ignoring_logic=(
                                saving / repair if repair else None
                            ),
                            code_identity=array_identity(result["codes"]),
                            exponent_identity=array_identity(result["exponent"]),
                            fractional_identity=(
                                array_identity(result["fractional"])
                                if fractional
                                else None
                            ),
                            same_point_codes_and_scales=True,
                            same_fractional_codes=True if fractional else None,
                        )
                    )
    return (
        dict(
            rows=rows,
            full_lossless_source_bytes=packed.payload_bytes,
            full_lossless_tail_bytes=packed.tails.nbytes,
            negative_zero_tail_values=int((packed.tails == 32768).sum()),
            raw_captured_bf16_bytes=raw.size * 2,
            saved_source_numeric_match=saved_source is not None,
            saved_source_byte_match=numeric_match,
        ),
        evidence,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, nargs="+", required=True)
    parser.add_argument("--observer", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.observer is not None and len(args.observer) != len(args.capture):
        parser.error("each optional observer capture must match one native capture")
    try:
        run(args)
    except Exception as error:
        path = args.output.resolve() / "report.json"
        if path.is_file():
            report = json.loads(path.read_text())
            report.update(status="failed", failure=repr(error))
            save_report(path, report)
        raise


def run(args):
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "winograd_prefix_refinement.py",
            "bf16_quantizer_storage.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        scope=__doc__,
        **provenance,
        captures=[],
        operators=[],
        limitations=[
            "Original BF16 backing remains resident; local prefixes are a cache view, not removal of the raw tensor",
            "A declared FP32 operation graph/POT8 baseline is preserved; arbitrary accelerator arithmetic is not covered",
            "Optional E7 preservation is separate from q8-only execution and does not establish a full runtime controller",
            "NHWC/NCHW addresses use actual captured positions, unit stride and padding1; implicit padding never causes a backing fetch",
            "Unique-cache storage counters omit tags/mapping, bank packing and finite capacity; these are optimistic lower bounds",
            "Fixed-format packet arrays include repeated captured windows; overlapping views are not counted as new backing tensors",
            "Extra bounds/encoding, two endpoint graphs, replay, conversion, ports and physical tier energy must be charged",
            "No receiving GEMM, new model/data download, modified network-quality or target timing/energy measurement",
        ],
    )
    save_report(args.output / "report.json", report)
    for capture_index, path in enumerate(args.capture):
        capture = json.loads(path.read_text())
        assert (
            capture["status"] == "complete"
            and capture["kind"] == "sana-common-output-winograd-selection-probe"
        )
        observer = None
        if args.observer:
            observer = json.loads(args.observer[capture_index].read_text())
            assert observer["status"] == "complete" and observer[
                "source_probe_sha256"
            ] == digest(path)
        report["captures"].append(
            dict(
                report=str(path.resolve().relative_to(ROOT)),
                sha256=digest(path),
                observer=(
                    dict(
                        report=str(
                            args.observer[capture_index].resolve().relative_to(ROOT)
                        ),
                        sha256=digest(args.observer[capture_index]),
                    )
                    if observer
                    else None
                ),
            )
        )
        for index, operator in enumerate(capture["operators"]):
            source_path = path.parent / operator["arrays"]
            assert digest(source_path) == operator["arrays_sha256"]
            with np.load(source_path, allow_pickle=False) as arrays:
                patches, selected = arrays["patches"], arrays["selected_indices"]
            saved_source = None
            if observer:
                record = observer["operators"][index]
                assert record["layer"] == operator["layer"]
                family = next(
                    row for row in record["families"] if row["family"] == "f2"
                )
                target = (
                    args.observer[capture_index].parent
                    / f"operator{index:03d}"
                    / family["arrays"]
                )
                assert digest(target) == family["arrays_sha256"]
                with np.load(target, allow_pickle=False) as arrays:
                    saved_source = arrays["source_fp32"]
            result, arrays = probe(patches, operator, selected, saved_source)
            target = args.output / f"capture{capture_index}-operator{index:02d}.npz"
            np.savez_compressed(target, **arrays)
            report["operators"].append(
                dict(
                    capture=capture_index,
                    layer=operator["layer"],
                    source_shape=list(patches.shape),
                    source_sha256=operator["arrays_sha256"],
                    **result,
                    arrays=str(target.relative_to(ROOT)),
                    arrays_sha256=digest(target),
                )
            )
            save_report(args.output / "report.json", report)
            print(
                capture_index,
                operator["layer"],
                "prefix queries and backing reads checked",
                flush=True,
            )
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
