"""Compare exact scale absorption with established POT continuation storage.

Frozen source patches only: no receiving product, weights, neural execution or
device timing. The GCD oracle concerns real encoded coefficients; source SSE
uses the explicitly rounded reconstruction and is a separate observation.
"""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from array_evidence_audit import digest
from bf16_query_window import as_float32, divided_integer_codes
from continuation_codec import EncodedCells, MaximumHeaders, encode, pack, recode, unpack
from convolution_query_geometry import query_groups, source_atoms
from exact_scale_reconciliation import contiguous_parts, minimum_lifted_peak
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name, "exact_scale_reconciliation.py", "bf16_query_window.py",
    "convolution_query_geometry.py", "continuation_codec.py", "range_class_headers.py",
    "winograd_input_encoding.py", "array_evidence_audit.py", "experiment_evidence.py",
)


def scale_counts(scales, codes, ids):
    divisors = np.gcd.reduce(np.abs(codes), axis=-1)
    peaks = np.max(np.abs(codes), axis=-1)
    shape = (len(scales), len(ids))
    widths = np.zeros(shape, dtype=np.uint16)
    parts = np.zeros(shape, dtype=np.uint8)
    runs = np.zeros(shape, dtype=np.uint8)
    for sample in range(len(scales)):
        for window, atoms in enumerate(ids):
            s, d, p = scales[sample, atoms], divisors[sample, atoms], peaks[sample, atoms]
            peak = minimum_lifted_peak(s, d, p)
            widths[sample, window] = 0 if not peak else 1 + peak.bit_length()
            parts[sample, window] = len(contiguous_parts(s, d, p))
            active = s[p != 0]
            runs[sample, window] = 1 + np.count_nonzero(active[1:] != active[:-1]) if len(active) else 0
    assert np.all(parts <= runs)
    return dict(minimum_signed_bits=widths, minimum_contiguous_parts=parts, active_scale_runs=runs)


def analyze(patches):
    if patches.ndim != 4 or patches.shape[-2:] != (6, 6):
        raise ValueError("NCHW source patches with a 6x6 spatial extent required")
    size, groups = query_groups(patches.shape[1])
    values = source_atoms(patches, size)
    assert values.dtype == np.float32 and not np.any(values.view(np.uint32) & 65535)
    words = (values.view(np.uint32) >> 16).astype(np.uint16)
    maximum_words = (words & 0x7FFF).max(axis=-1)
    linear_scales = np.float32(as_float32(maximum_words) / np.float32(127))
    linear_codes = divided_integer_codes(words, linear_scales, 8)
    # Existing historical codec: reuse its packed side bits and typed headers.
    tensor = torch.from_numpy(values.reshape(len(values), -1)).bfloat16()
    stored = encode(tensor, group=size, header_format="bf16")
    source_codes = stored.codes.reshape(values.shape)
    side = unpack(stored.continuation, tensor.shape[-1]).reshape(values.shape)
    source_maximum = stored.headers.maximum
    source_exponents = stored.headers.exponents(8).numpy()
    pot_scales = np.ldexp(np.ones_like(source_exponents, dtype=np.float32), source_exponents)
    if not np.isfinite(pot_scales).all() or np.any(pot_scales <= 0):
        raise ValueError("POT scale outside this FP32 comparison domain")
    pot_codes = source_codes.numpy().astype(np.int16)
    arrays = dict(source_maximum_words=maximum_words)
    summaries = []
    for index, ids in enumerate(groups):
        original_words = words[:, ids, :].reshape(len(patches), len(ids), -1)
        original = as_float32(original_words)
        lanes = original.shape[-1]
        selected_codes = source_codes[:, ids, :].reshape(len(patches), len(ids), lanes)
        selected_side = pack(side[:, ids, :].reshape(selected_codes.shape))
        selected_headers = MaximumHeaders(source_maximum[:, ids])
        encoded = EncodedCells(selected_codes, selected_side, selected_headers, size)
        coarse = selected_headers.exponents(8, grouping=ids.shape[1])
        actual = recode(encoded, coarse, block=lanes).numpy().astype(np.int16)
        plain = recode(EncodedCells(selected_codes, None, selected_headers, size), coarse,
                       block=lanes).numpy().astype(np.int16)
        step = np.ldexp(np.ones(coarse.shape[:-1], dtype=np.float32), coarse.numpy()[..., 0])
        reference = divided_integer_codes(original_words, step, 8)
        np.testing.assert_array_equal(actual, reference)
        linear_step = np.float32(as_float32((original_words & 0x7FFF).max(axis=-1)) / np.float32(127))
        linear_late = divided_integer_codes(original_words, linear_step, 8)
        observations = dict(pot_continuation_changes=np.count_nonzero(actual != reference, axis=-1),
                            pot_plain_early_changes=np.count_nonzero(plain != reference, axis=-1))
        for name, reconstructed in (
            ("late_pot_sse", np.float32(reference.astype(np.float32) * step[..., None])),
            ("late_linear_sse", np.float32(linear_late.astype(np.float32) * linear_step[..., None])),
            ("early_pot_sse", np.float32(pot_codes[:, ids, :].astype(np.float32)
                                         * pot_scales[:, ids, None]).reshape(original.shape)),
        ):
            observations[name] = np.square(reconstructed.astype(np.float64) - original.astype(np.float64)).sum(axis=-1)
        for policy, scales, codes in (("linear", linear_scales, linear_codes),
                                      ("pot", pot_scales, pot_codes)):
            observations.update({policy + "_" + name: array
                                 for name, array in scale_counts(scales, codes, ids).items()})
        arrays.update({f"g{index}_{name}": array for name, array in observations.items()})
        summaries.append(dict(group=index, valid_lanes=lanes,
                              totals={name: float(array.sum()) if name.endswith("sse") else int(array.sum())
                                      for name, array in observations.items()
                                      if not name.endswith("minimum_signed_bits")}))
    return arrays, dict(source_values=words.size, query_groups=sum(len(ids) * len(patches) for ids in groups),
                        groups=summaries, source_atom_size=size,
                        source_pot9_payload_bytes=stored.payload_bytes,
                        source_early8_payload_bytes=words.size + 2 * maximum_words.size,
                        source_window11_payload_bytes=words.size * 11 // 8 + 2 * maximum_words.size)


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    metadata = json.loads(args.input_manifest.read_text())
    with ZipFile(args.input_manifest.parent / metadata["archive"]) as archive:
        parent = json.loads(archive.read("report.json"))
    output = args.output.resolve()
    output.relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", **provenance, operators=[], totals={},
                  parent_sha256=digest(args.input_manifest),
                  limits=["Real encoded-operator absorption, not finite FP32 tensor or dot equality.",
                          "Exact GCD uses offline Fraction arithmetic; not proposed online controller cost.",
                          "Contiguous parts do not bound native local-scale hardware or weight-specific rewrites.",
                          "POT9 is the established continuation codec, not a new format.",
                          "Sampled source SSE and logical bytes are not task quality or device energy."])
    for number, old in enumerate(parent["operators"]):
        path = ROOT / metadata["public_sources"][old["source_archive"]]
        assert digest(path) == old["source_sha256"]
        with np.load(path, allow_pickle=False) as archive:
            patches = archive["patches"]
        arrays, summary = analyze(patches)
        file = output / f"operator{number:02d}.npz"
        np.savez_compressed(file, **arrays)
        report["operators"].append(dict(capture=old["capture"], layer=old["layer"],
                                         source=str(path.relative_to(ROOT)), source_sha256=old["source_sha256"],
                                         arrays=file.name, sha256=digest(file), **summary))
        for group in summary["groups"]:
            for name, value in group["totals"].items():
                report["totals"][name] = report["totals"].get(name, 0) + value
        save_report(output / "report.json", report)
        print(json.dumps(dict(operator=number, layer=old["layer"])), flush=True)
    report["status"] = "complete"
    save_report(output / "report.json", report)
    print(json.dumps(report["totals"]))


if __name__ == "__main__":
    main()
