"""Compare late-query windows with counted lossless controls on frozen sources.

No model parameters, neural evaluation, receiving product or GPU kernel runs.
All per-cell observations are retained. The transfer alternatives are declared
alignment counts, not a reconstruction of an accelerator's unknown bank mapping.
"""

import argparse
from itertools import chain
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from bf16_query_window import as_float32, divided_integer_codes, encode
from bf16_storage_controls import cell_costs
from experiment_evidence import save_report, source_provenance
from frozen_affine9_sources import ltx_sources, sana_sources


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "bf16_query_window.py",
    "bf16_storage_controls.py",
    "frozen_affine9_sources.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def source_segments(values, nominal_size):
    """Keep row tails at their actual aligned length; introduce no padding."""
    if values.ndim != 2 or values.shape[-1] % 8:
        raise ValueError("nonempty rows aligned to eight source values required")
    length = values.shape[-1]
    whole = length // nominal_size * nominal_size
    if whole:
        yield nominal_size, values[:, :whole]
    if whole < length:
        yield length - whole, values[:, whole:]


def analyze(values, size):
    assert values.dtype == np.float32 and values.shape[-1] % size == 0
    assert np.all((values.view(np.uint32) & 65535) == 0)
    words = (values.view(np.uint32) >> 16).astype(np.uint16).reshape(-1, size)
    stored = encode(words)
    decoded = stored.decode_words()
    control = cell_costs(words)
    original_magnitude = words & 0x7FFF
    discarded = (decoded == 0) & (original_magnitude != 0)
    tail_count = np.count_nonzero(discarded, axis=-1).astype(np.uint16)
    assert np.array_equal(decoded[~discarded & (original_magnitude != 0)],
                          words[~discarded & (original_magnitude != 0)])
    query = np.full(words.shape[0], 2 + size * 11 // 8, dtype=np.int32)
    assert stored.logical_bytes == int(query.sum())
    records = dict(maximum_word=stored.maximum_words, tail_count=tail_count,
                   span_bytes=control["span"], dictionary_bytes=control["dictionary"],
                   lossless_bytes=control["chosen"], lossless_mode=control["mode"],
                   exponent_span_width=control["exponent_span_width"],
                   unique_exponents=control["unique_exponents"])
    query_checks = []
    for union in (1, 2, 8):
        receiver_size = size * union
        if values.shape[-1] % receiver_size:
            continue
        original = words.reshape(-1, receiver_size)
        restored = decoded.reshape(-1, receiver_size)
        maximum = as_float32((original & 0x7FFF).max(axis=-1))
        for bits in (4, 8):
            scale = np.float32(maximum / np.float32((1 << (bits - 1)) - 1))
            actual = divided_integer_codes(restored, scale, bits)
            reference = divided_integer_codes(original, scale, bits)
            mismatch = np.count_nonzero(actual != reference)
            assert mismatch == 0
            query_checks.append(dict(bits=bits, union_cells=union,
                                     scalar_queries=int(actual.size), mismatches=int(mismatch)))
    formats = dict(raw=np.full_like(query, 2 * size), query=query,
                   query_with_two_fp32_moments=query + 8, lossless=control["chosen"])
    totals = {name: int(cost.sum()) for name, cost in formats.items()}
    transfers = {}
    for alignment in (2, 16, 32, 64, 256):
        transfers[str(alignment)] = {
            name: dict(independent_cell_bytes=int((((cost + alignment - 1) // alignment) * alignment).sum()),
                       concatenated_bytes=int((int(cost.sum()) + alignment - 1) // alignment * alignment))
            for name, cost in formats.items()
        }
    return records, dict(
        cells=len(words), values=int(words.size), cell_size=size,
        totals=totals, query_checks=query_checks, transfers=transfers,
        discarded_values=int(tail_count.sum()), cells_with_nonzero_tail=int(np.count_nonzero(tail_count)),
        cells_query_smaller=int(np.count_nonzero(query < control["chosen"])),
        cells_lossless_smaller=int(np.count_nonzero(query > control["chosen"])),
        cells_equal=int(np.count_nonzero(query == control["chosen"])),
        lossless_modes={str(mode): int(np.count_nonzero(control["mode"] == mode)) for mode in range(3)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    capture = ROOT / "results/sana-projection-capture-20261202"
    sana_frozen = ROOT / "results/fused-center-sana-receivers-20261208/report.json"
    receiver = ROOT / "results/high-fifo-real-receiver-20261207/report.json"
    native_parent = ROOT / "results/ltx-portable-native-projections-v2-20261202"
    ltx_frozen = ROOT / "results/fused-center-ltx-receivers-20261208/report.json"
    parents = (capture / "report.json", sana_frozen, receiver,
               native_parent / "report.json", ltx_frozen)
    result = dict(
        status="running", **provenance, calls=[], aggregates={},
        parents={str(path.relative_to(ROOT)): digest(path) for path in parents},
        model_parameter_bytes_read=0,
        limitations=[
            "Fixed saved source rows, not independent prompts, full-model frequency or unique source-pixel traffic.",
            "The window preserves admitted integer queries, not raw BF16/moments/FP8/partial-cell maxima.",
            "Lossless controls are explicitly priced formats, not reproduced ZipServ/DFloat11 encoders or an optimal compression frontier.",
            "All lossless modes pay two header bytes per cell, including raw escapes; raw standalone baseline pays none.",
            "Whole-cell unions only; scalar tests cover the explicit FP32 divide/RNE/clamp path, not reciprocal/FTZ alternatives.",
            "Two extra FP32 moments add eight bytes per cell; observer arithmetic and sufficiency are not established by this byte scenario.",
            "Alignment counts exclude addresses, bank conflicts, codec operation/area/energy, and actual output/weight traffic.",
            "No receiving product, NN, parameters, CUDA run or new capture is involved.",
        ],
    )
    readers = chain(sana_sources(ROOT, capture, sana_frozen),
                    ltx_sources(ROOT, receiver, native_parent, ltx_frozen))
    for index, (tags, values, _) in enumerate(readers):
        call = dict(**tags, shape=list(values.shape), cases=[])
        for nominal in (32, 256):
            key = f"{tags['network']}/{tags['operation']}/g{nominal}"
            aggregate = result["aggregates"].setdefault(key, dict(calls=0, cells=0, values=0, totals={}))
            aggregate["calls"] += 1
            for size, segment in source_segments(values, nominal):
                arrays, summary = analyze(segment, size)
                name = f"call{index:03d}-g{nominal}-n{size}.npz"
                np.savez_compressed(args.output / name, **arrays)
                summary.update(nominal_cell_size=nominal, arrays=name,
                               arrays_sha256=digest(args.output / name))
                call["cases"].append(summary)
                aggregate["cells"] += summary["cells"]
                aggregate["values"] += summary["values"]
                for field, number in summary["totals"].items():
                    aggregate["totals"][field] = aggregate["totals"].get(field, 0) + number
        result["calls"].append(call)
        save_report(args.output / "report.json", result)
    assert len(result["calls"]) == 68
    result["status"] = "complete"
    save_report(args.output / "report.json", result)
    print(json.dumps(result["aggregates"], indent=2), flush=True)


if __name__ == "__main__":
    main()
