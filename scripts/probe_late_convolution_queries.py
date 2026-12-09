"""Gate late-query storage on frozen, overlapping convolution source patches.

No model, checkpoint, receiving product or GPU is read or executed. All query
groups and per-group diagnostics are retained. Bit identity to the late INT8
baseline is not itself a task-quality benefit over another scale policy.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from bf16_query_window import as_float32, divided_integer_codes, encode
from bf16_storage_controls import cell_costs
from convolution_query_geometry import (
    has_spatial_context, padded_layer_scope, query_groups, source_atoms,
)
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name, "convolution_query_geometry.py", "bf16_query_window.py",
    "bf16_storage_controls.py", "array_evidence_audit.py", "experiment_evidence.py",
)


def analyze(patches):
    if patches.dtype != np.float32 or patches.shape[-2:] != (6, 6):
        raise ValueError("saved FP32 containers of 6x6 BF16 patches required")
    if np.any(patches.view(np.uint32) & 65535):
        raise ValueError("original patches must contain BF16 values")
    channels = patches.shape[1]
    size, groups = query_groups(channels)
    if size % 8:
        raise ValueError("source atom is not supported by the packed encoder")
    values = source_atoms(patches, size)
    words = (values.view(np.uint32) >> 16).astype(np.uint16)
    stored = encode(words)
    restored = stored.decode_words()
    maxima = as_float32(stored.maximum_words)
    early_scale = np.float32(maxima / np.float32(127))
    early_codes = divided_integer_codes(words, early_scale, 8)
    early_values = np.float32(early_codes.astype(np.float32) * early_scale[..., None])
    lossless = cell_costs(words)
    arrays = dict(source_maximum_words=stored.maximum_words,
                  lossless_bytes=lossless["chosen"], lossless_modes=lossless["mode"])
    rows = []
    for group, ids in enumerate(groups):
        original = words[:, ids, :].reshape(len(patches), len(ids), -1)
        decoded = restored[:, ids, :].reshape(original.shape)
        query_maximum = (original & 0x7FFF).max(axis=-1)
        header_maximum = stored.maximum_words[:, ids].max(axis=-1)
        np.testing.assert_array_equal(query_maximum, header_maximum)
        scale = np.float32(as_float32(query_maximum) / np.float32(127))
        reference = divided_integer_codes(original, scale, 8)
        actual = divided_integer_codes(decoded, scale, 8)
        np.testing.assert_array_equal(actual, reference)
        early = early_values[:, ids, :].reshape(original.shape)
        ratios = np.zeros_like(early)
        np.divide(early, scale[..., None], out=ratios, where=scale[..., None] != 0)
        requantized = np.clip(np.rint(ratios), -127, 127).astype(np.int16)
        early_atom_scales = early_scale[:, ids]
        scale_runs = 1 + np.count_nonzero(
            early_atom_scales[..., 1:] != early_atom_scales[..., :-1], axis=-1
        )
        original_values = as_float32(original).astype(np.float64)
        reference_values = np.float32(reference.astype(np.float32) * scale[..., None])
        requantized_values = np.float32(requantized.astype(np.float32) * scale[..., None])
        records = dict(
            atom_ids=ids, query_maximum_words=query_maximum,
            mixed_spatial_group=has_spatial_context(ids, channels, size),
            early_scale_runs=scale_runs.astype(np.uint16),
            requantized_code_changes=np.count_nonzero(requantized != reference, axis=-1),
            carrier_code_changes=np.count_nonzero(actual != reference, axis=-1),
            late_sse=np.square(reference_values.astype(np.float64) - original_values).sum(axis=-1),
            early_independent_sse=np.square(early.astype(np.float64) - original_values).sum(axis=-1),
            early_requantized_sse=np.square(requantized_values.astype(np.float64) - original_values).sum(axis=-1),
        )
        arrays.update({f"g{group}_{name}": array for name, array in records.items()})
        rows.append(dict(group=group, valid_lanes=original.shape[-1], atoms=ids.shape[1],
                         mixed_spatial=bool(records["mixed_spatial_group"].any()),
                         queries=int(reference.size), carrier_code_changes=0,
                         requantized_code_changes=int(records["requantized_code_changes"].sum()),
                         early_scale_runs=int(scale_runs.sum()),
                         sse={name: float(records[name].sum()) for name in
                              ("late_sse", "early_independent_sse", "early_requantized_sse")}))
    atom_count = int(stored.maximum_words.size)
    storage = dict(raw_bytes=words.nbytes, carrier_bytes=stored.logical_bytes,
                   early_int8_bytes=int(words.size) + 2 * atom_count,
                   lossless_bytes=int(lossless["chosen"].sum()))
    alignment = {str(unit): {name: atom_count * ((cost + unit - 1) // unit * unit)
                             for name, cost in (("raw", 2 * size),
                                                ("carrier", 2 + size * 11 // 8),
                                                ("early8", size + 2))}
                 for unit in (2, 16, 32, 64, 256)}
    return arrays, dict(atom_size=size, stored_values=int(words.size), atoms=atom_count,
                        patch_count=len(patches), source_channels=channels,
                        groups=rows, storage=storage,
                        independent_atom_aligned_storage_bytes=alignment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = args.parent.resolve()
    output = args.output.resolve()
    parent.relative_to(ROOT)
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    work = json.loads(gzip.decompress(parent.read_bytes()))
    report = dict(status="running", **provenance, parent=str(parent.relative_to(ROOT)),
                  parent_sha256=digest(parent), operators=[], parameter_bytes_read=0,
                  limitations=[
                      "Two fixed capture sets of sampled patches; overlapping regions may repeat source pixels.",
                      "All sixteen valid windows of each 6x6 patch, not a changed model or full input coverage.",
                      "Exactness concerns FP32 division/RNE/clamp and unchanged per-group maxima only.",
                      "Early independently scaled INT8 changes dot-product scale work; no free K256 instruction is assumed.",
                      "Line buffers/fused quantization and decoded caches can change physical costs.",
                      "No MAC or byte count is a hardware energy, latency or task-quality result.",
                  ])
    for capture_index, capture_entry in enumerate(work["captures"]):
        path = ROOT / capture_entry["report"]
        assert digest(path) == capture_entry["sha256"]
        capture = json.loads(path.read_text())
        for index, operator in enumerate(capture["operators"]):
            archive = path.parent / operator["arrays"]
            assert digest(archive) == operator["arrays_sha256"]
            with np.load(archive, allow_pickle=False) as data:
                patches = data["patches"]
            arrays, summary = analyze(patches)
            summary["full_layer_scope"] = padded_layer_scope(
                operator["input_shape"], operator["output_shape"]
            )
            name = f"capture{capture_index}-operator{index:02d}.npz"
            np.savez_compressed(output / name, **arrays)
            report["operators"].append(dict(
                capture=capture_index, layer=operator["layer"],
                source_archive=str(archive.relative_to(ROOT)), source_sha256=digest(archive),
                input_shape=operator["input_shape"], output_shape=operator["output_shape"],
                arrays=name, arrays_sha256=digest(output / name), **summary))
            save_report(output / "report.json", report)
            print(json.dumps(dict(capture=capture_index, layer=operator["layer"],
                                  atom=summary["atom_size"], groups=len(summary["groups"]))), flush=True)
    report["status"] = "complete"
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
