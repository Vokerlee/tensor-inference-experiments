"""Frozen-source read-granularity gate; not target timing or a bank mapping.

Each separately named allocation begins at a transfer-aligned address. Cold
queries share no fetched words. Patch unions are an optimistic perfect cache,
not an implementation. Full source representations are still written/stored.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from bf16_query_window import as_float32, divided_integer_codes, encode as window_encode
from continuation_codec import encode as pot_encode, unpack
from convolution_query_geometry import query_groups, source_atoms
from experiment_evidence import source_provenance

EXP = Path(__file__).resolve().parents[1]
SOURCES = (Path(__file__).name, "bf16_query_window.py", "continuation_codec.py",
           "convolution_query_geometry.py", "winograd_input_encoding.py",
           "range_class_headers.py", "experiment_evidence.py", "array_evidence_audit.py")

UNITS = (2, 16, 32, 64, 256)
STREAMS = ("header", "raw", "packed11", "high", "fine_full", "fine_selected",
           "pot_side_full", "pot_side_selected")
LAYOUTS = {
    "raw": ("raw",),
    "raw_cached_max": ("header", "raw"),
    "packed11": ("header", "packed11"),
    "split11_full": ("header", "high", "fine_full"),
    "split11_selected": ("header", "high", "fine_selected"),
    "early8": ("header", "high"),
    "pot9_full": ("header", "high", "pot_side_full"),
    "pot9_selected": ("header", "high", "pot_side_selected"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode_signed(codes, base):
    magnitude = np.where(codes == 0, 0, base[..., None] + np.abs(codes))
    return (magnitude | np.where(codes < 0, 0x8000, 0)).astype(np.uint16)


def line_counts(ids, atom_bytes, mask=None):
    """Independent aligned streams: exact unique line counts per final row."""
    addresses = ids[..., None].astype(np.int64) * atom_bytes + np.arange(atom_bytes)
    addresses = addresses.reshape(*ids.shape[:-1], -1)
    selected = None if mask is None else mask.reshape(addresses.shape)
    counts = []
    for unit in UNITS:
        lines = addresses // unit
        if selected is not None:
            lines = np.where(selected, lines, -1)
        lines.sort(axis=-1)
        starts = np.concatenate((np.ones((*lines.shape[:-1], 1), dtype=bool),
                                 lines[..., 1:] != lines[..., :-1]), axis=-1)
        counts.append(np.count_nonzero(starts & (lines >= 0), axis=-1))
    return np.stack(counts, axis=-1).astype(np.int32)


def byte_masks(lanes):
    return lanes.reshape(*lanes.shape[:-1], -1, 8).any(axis=-1)


def exact_endpoint_gate(words, maxima):
    """Return signed window codes and endpoints, independently of serialization."""
    base = np.maximum(maxima.astype(np.int32) - 1023, 0)
    delta = np.maximum((words & 0x7FFF).astype(np.int32) - base[..., None], 0)
    signed = np.where(words & 0x8000, -delta, delta).astype(np.int16)
    high = signed >> 3
    low = signed & 7
    np.testing.assert_array_equal((high << 3) | low, signed)
    retained = decode_signed(signed, base)
    np.testing.assert_array_equal(retained, window_encode(words).decode_words())
    bound = np.minimum(maxima.astype(np.int32), 1023)[..., None]
    lower = np.maximum(-bound, high.astype(np.int32) * 8)
    upper = np.minimum(bound, high.astype(np.int32) * 8 + 7)
    assert np.all(lower <= signed) and np.all(signed <= upper)
    return retained, decode_signed(lower, base), decode_signed(upper, base)


def verify_toys():
    # Every signed high-byte interval for several clipped maxima, all source
    # codes inside it, frozen positive scales: no samples of just endpoints.
    checked = 0
    for maximum in (0, 7, 127, 1023, 16256, 32639):
        bound = min(maximum, 1023)
        code = np.arange(-bound, bound + 1, dtype=np.int16)
        padded = np.pad(code, (0, (-len(code)) % 8))
        base = np.array([max(maximum - 1023, 0)], dtype=np.int32)
        words = decode_signed(padded[None], base)
        for factor in (1, 2, 16):
            scale = np.float32(as_float32(np.array([maximum], dtype=np.uint16))
                               / np.float32(127) * np.float32(factor))
            if maximum and (not np.isfinite(scale).all() or np.any(scale == 0)):
                continue
            high = padded.astype(np.int32) >> 3
            lower = decode_signed(np.maximum(-bound, high * 8)[None], base)
            upper = decode_signed(np.minimum(bound, high * 8 + 7)[None], base)
            qlo = divided_integer_codes(lower, scale)
            qhi = divided_integer_codes(upper, scale)
            actual = divided_integer_codes(words, scale)
            assert np.all(qlo <= actual) and np.all(actual <= qhi)
            assert np.all(actual[qlo == qhi] == qlo[qlo == qhi])
            checked += len(code)
    # Byte-level independent Python sets, including boundary overlap, empty
    # selection and addresses from nonadjacent atoms.
    ids = np.array([[[0, 1, 3], [1, 2, 3]]], dtype=np.int32)
    mask = (np.arange(2 * 3 * 44).reshape(1, 2, 3, 44) % 7) == 1
    for width, chosen in ((44, mask), (44, None), (6, np.zeros((1, 2, 3, 6), bool))):
        result = line_counts(ids, width, chosen)
        for row in range(2):
            for index, unit in enumerate(UNITS):
                addresses = {int(atom) * width + byte for a, atom in enumerate(ids[0, row])
                             for byte in range(width)
                             if chosen is None or chosen[0, row, a, byte]}
                assert result[0, row, index] == len({address // unit for address in addresses})
    return dict(exhaustive_interval_codes=checked, set_count_cases=30)


def analyze(patches):
    size, groups = query_groups(patches.shape[1])
    values = source_atoms(patches, size)
    assert values.dtype == np.float32 and not np.any(values.view(np.uint32) & 65535)
    words = (values.view(np.uint32) >> 16).astype(np.uint16)
    maximum_words = (words & 0x7FFF).max(axis=-1)
    retained, lower, upper = exact_endpoint_gate(words, maximum_words)
    tensor = torch.from_numpy(values.reshape(len(values), -1)).bfloat16()
    stored = pot_encode(tensor, group=size, header_format="bf16")
    pot_codes = stored.codes.numpy().astype(np.int16).reshape(words.shape)
    pot_side = unpack(stored.continuation, tensor.shape[-1]).numpy().reshape(words.shape)
    pot_exponent = stored.headers.exponents(8).numpy()
    samples, atoms = words.shape[:2]
    global_ids = np.arange(samples * atoms, dtype=np.int32).reshape(samples, atoms)
    widths = dict(header=2, raw=2 * size, packed11=11 * size // 8, high=size,
                  fine_full=3 * size // 8, fine_selected=3 * size // 8,
                  pot_side_full=size // 8, pot_side_selected=size // 8)
    union = {scope: dict(active=np.zeros((samples, atoms), bool),
                         fine=np.zeros((samples, atoms, 3 * size // 8), bool),
                         pot=np.zeros((samples, atoms, size // 8), bool))
             for scope in ("all", "mixed")}
    arrays = dict(source_maximum_words=maximum_words)
    totals = {scope: defaultdict(int) for scope in union}
    for group, ids in enumerate(groups):
        query_words = words[:, ids, :].reshape(samples, len(ids), -1)
        scales = np.float32(as_float32(maximum_words[:, ids].max(axis=-1)) / np.float32(127))
        def q(selected):
            return divided_integer_codes(selected[:, ids, :].reshape(query_words.shape), scales)
        reference = q(words)
        full = q(retained)
        qlo, qhi = q(lower), q(upper)
        np.testing.assert_array_equal(full, reference)
        assert np.all(qlo <= full) and np.all(full <= qhi)
        uncertain = (qlo != qhi).reshape(samples, len(ids), ids.shape[-1], size)
        selected = np.where((qlo == qhi), qlo, full)
        np.testing.assert_array_equal(selected, reference)
        fine_mask = np.tile(byte_masks(uncertain), (1, 1, 1, 3))
        coarse = np.max(np.where(maximum_words[:, ids] > 0, pot_exponent[:, ids], -10000), axis=-1)
        active = np.any(maximum_words[:, ids] > 0, axis=-1)
        coarse = np.where(active, coarse, 0)
        shift = np.where(maximum_words[:, ids] > 0,
                         coarse[..., None] - pot_exponent[:, ids], 0).clip(0, 8)
        codes = pot_codes[:, ids, :]
        base = codes >> shift[..., None]
        remainder = codes - (base << shift[..., None])
        half = 1 << (np.maximum(shift, 1) - 1)
        ties = (shift[..., None] > 0) & (remainder == half[..., None])
        # Only halfway values can observe the retained side bit. Side-free
        # parity elsewhere gives exactly the historical full-side result.
        parity = (base & 1) != 0
        side = np.where(ties, pot_side[:, ids, :], parity)
        refined = base + ((shift[..., None] > 0) &
                          ((remainder > half[..., None]) |
                           ((remainder == half[..., None]) & side)))
        step = np.ldexp(np.ones_like(coarse, dtype=np.float32), coarse)
        direct = divided_integer_codes(query_words, step)
        np.testing.assert_array_equal(refined.reshape(query_words.shape), direct)
        pot_mask = byte_masks(ties)
        addresses = global_ids[:, ids]
        pixel_ids = ids // (patches.shape[1] // size)
        mixed = np.any(pixel_ids != pixel_ids[:, :1], axis=-1)
        arrays.update({f"g{group}_atom_ids": ids,
                       f"g{group}_uncertain_lanes": np.packbits(uncertain, axis=-1, bitorder="little"),
                       f"g{group}_pot_tie_lanes": np.packbits(ties, axis=-1, bitorder="little")})
        counts = {name: line_counts(addresses, width,
                                    fine_mask if name == "fine_selected" else
                                    pot_mask if name == "pot_side_selected" else None)
                  for name, width in widths.items()}
        arrays.update({f"g{group}_lines_{name}": count for name, count in counts.items()})
        arrays[f"g{group}_uncertain_counts"] = uncertain.sum(axis=(-2, -1)).astype(np.int16)
        arrays[f"g{group}_pot_tie_counts"] = ties.sum(axis=(-2, -1)).astype(np.int16)
        for scope, state in union.items():
            included = np.ones(len(ids), bool) if scope == "all" else mixed
            stats = totals[scope]
            stats["queries"] += samples * int(included.sum())
            stats["query_values"] += samples * int(included.sum()) * query_words.shape[-1]
            stats["uncertain_values"] += int(uncertain[:, included].sum())
            stats["pot_tie_values"] += int(ties[:, included].sum())
            for name, count in counts.items():
                for position, unit in enumerate(UNITS):
                    stats[f"cold_{name}_u{unit}"] += int(count[:, included, position].sum()) * unit
            for window in np.flatnonzero(included):
                state["active"][:, ids[window]] = True
                state["fine"][:, ids[window], :] |= fine_mask[:, window]
                state["pot"][:, ids[window], :] |= pot_mask[:, window]
    # Union of actual requested bytes across ALL K groups and windows, keeping
    # patches separate even when their underlying image neighborhoods overlap.
    for scope, state in union.items():
        arrays[f"{scope}_unique_active_atoms"] = np.packbits(state["active"], axis=-1, bitorder="little")
        for name, width in widths.items():
            selected = state["active"][..., None]
            if name == "fine_selected":
                selected = state["fine"]
            elif name == "pot_side_selected":
                selected = state["pot"]
            else:
                selected = np.broadcast_to(selected, (samples, atoms, width))
            count = line_counts(global_ids, width, selected)
            arrays[f"{scope}_unique_lines_{name}"] = count
            for position, unit in enumerate(UNITS):
                totals[scope][f"unique_{name}_u{unit}"] = int(count[:, position].sum()) * unit
        arrays[f"{scope}_unique_fine_bytes"] = np.packbits(state["fine"], axis=-1, bitorder="little")
        arrays[f"{scope}_unique_pot_bytes"] = np.packbits(state["pot"], axis=-1, bitorder="little")
    return arrays, dict(source_values=words.size, atom_size=size, samples=samples,
                        source_atoms=samples * atoms, totals=totals,
                        logical_source_bytes={name: sum(samples * atoms * widths[s] for s in streams)
                                              for name, streams in LAYOUTS.items()})


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.relative_to(EXP / "results")
    destination.mkdir(parents=True, exist_ok=False)
    manifest_path = args.input_manifest.resolve()
    capsule = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    assert sha(capsule / manifest["archive"]) == manifest["archive_sha256"]
    with ZipFile(capsule / manifest["archive"]) as archive:
        parent = json.loads(archive.read("report.json"))
    report = dict(status="running", **source_provenance(EXP, SOURCES),
                  parent_sha256=sha(manifest_path),
                  units=list(UNITS), layouts=LAYOUTS, toys=verify_toys(), operators=[])
    for number, old in enumerate(parent["operators"]):
        source = EXP / manifest["public_sources"][old["source_archive"]]
        assert sha(source) == old["source_sha256"]
        with np.load(source, allow_pickle=False) as data:
            arrays, summary = analyze(data["patches"])
        target = destination / f"operator{number:02d}.npz"
        np.savez_compressed(target, **arrays)
        report["operators"].append(dict(layer=old["layer"], capture=old["capture"],
                                         source=str(source.relative_to(EXP)),
                                         source_sha256=sha(source), arrays=target.name,
                                         sha256=sha(target), **summary))
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(dict(operator=number, layer=old["layer"],
                             uncertain=summary["totals"]["all"]["uncertain_values"],
                             ties=summary["totals"]["all"]["pot_tie_values"])), flush=True)
    report["status"] = "complete"
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
