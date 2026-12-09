"""Replay every saved query from existing public source patches, independently.

No producer modules are imported. Original patches are read from earlier tracked
evidence; they are not duplicated by this capsule. Actual bit packing is covered
by the earlier serializer tests, not by this numerical reconstruction audit.
"""

import hashlib
from io import BytesIO
import json
from math import gcd
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def floating(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def quantize(values, scales):
    ratio = np.zeros_like(values)
    np.divide(values, scales[..., None], out=ratio, where=scales[..., None] != 0)
    return np.clip(np.rint(ratio), -127, 127).astype(np.int16)


def border_counts(channels, outputs, height, width, batch):
    """Explicit 2D tap masks, separate from the producer's boundary classes."""
    y = np.arange(height)[:, None]
    x = np.arange(width)[None, :]
    mixed = live = mixed_live = 0
    for start in range(0, channels * 9, 256):
        end = min(start + 256, channels * 9)
        tap_count = np.zeros((height, width), dtype=np.uint8)
        products = np.zeros((height, width), dtype=np.uint16)
        for tap in range(9):
            lanes = max(0, min(end, (tap + 1) * channels) - max(start, tap * channels))
            if not lanes:
                continue
            valid = ((y + tap // 3 >= 1) & (y + tap // 3 <= height)
                     & (x + tap % 3 >= 1) & (x + tap % 3 <= width))
            tap_count += valid
            products += valid.astype(np.uint16) * lanes
        active = tap_count >= 2
        mixed += int(active.sum())
        live += int(products.sum())
        mixed_live += int(products[active].sum())
    return dict(
        direct_k256_vectors=batch * height * width * ((outputs + 127) // 128) * ((9 * channels + 255) // 256),
        mixed_spatial_k256_vectors=batch * mixed * ((outputs + 127) // 128),
        nominal_scalar_products=batch * height * width * outputs * channels * 9,
        nonpadding_scalar_products=batch * live * outputs,
        mixed_spatial_nonpadding_scalar_products=batch * mixed_live * outputs,
    )


def main():
    directory = Path(__file__).resolve().parent
    root = directory.parents[2]
    manifest = json.loads((directory / "manifest.json").read_text())
    raw = (directory / "evidence.zip").read_bytes()
    assert sha(raw) == manifest["archive_sha256"]
    queries = changes = 0
    with ZipFile(BytesIO(raw)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        for name, receipt in manifest["members"].items():
            value = archive.read(name)
            assert len(value) == receipt["bytes"] and sha(value) == receipt["sha256"]
        report = json.loads(archive.read("report.json"))
        assert report["status"] == "complete" and len(report["operators"]) == 48
        for entry in report["operators"]:
            source = root / manifest["public_sources"][entry["source_archive"]]
            assert sha(source.read_bytes()) == entry["source_sha256"]
            with np.load(source, allow_pickle=False) as data:
                patches = data["patches"]
            channels = patches.shape[1]
            size = gcd(channels, 256)
            words = (patches.transpose(0, 2, 3, 1).copy().view(np.uint32) >> 16).astype(np.uint16)
            words = words.reshape(len(patches), -1, size)
            maximum = (words & 0x7FFF).max(axis=-1)
            cutoff = np.maximum(maximum.astype(np.int32) - 1023, 0)
            restored = np.where((words & 0x7FFF) > cutoff[..., None], words, 0).astype(np.uint16)
            early_scales = np.float32(floating(maximum) / np.float32(127))
            early = np.float32(quantize(floating(words), early_scales).astype(np.float32) * early_scales[..., None])
            saved_raw = archive.read(entry["arrays"])
            assert sha(saved_raw) == entry["arrays_sha256"]
            with np.load(BytesIO(saved_raw), allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["source_maximum_words"], maximum)
                atom_grid = np.arange(36 * channels // size).reshape(6, 6, channels // size)
                windows = np.stack([atom_grid[y:y + 3, x:x + 3].ravel()
                                    for y in range(4) for x in range(4)])
                for row in entry["groups"]:
                    group = row["group"]
                    prefix = f"g{group}_"
                    ids = windows[:, group * (256 // size):(group + 1) * (256 // size)]
                    np.testing.assert_array_equal(saved[prefix + "atom_ids"], ids)
                    shape = (len(patches), 16, -1)
                    original = words[:, ids, :].reshape(shape)
                    values = floating(original)
                    scales = np.float32(floating((original & 0x7FFF).max(axis=-1)) / np.float32(127))
                    reference = quantize(values, scales)
                    recoded = quantize(early[:, ids, :].reshape(shape), scales)
                    carrier = quantize(floating(restored[:, ids, :].reshape(shape)), scales)
                    np.testing.assert_array_equal(reference, carrier)
                    expected = np.count_nonzero(reference != recoded, axis=-1)
                    np.testing.assert_array_equal(expected, saved[prefix + "requantized_code_changes"])
                    assert not np.any(saved[prefix + "carrier_code_changes"])
                    query_max = (original & 0x7FFF).max(axis=-1)
                    np.testing.assert_array_equal(query_max, saved[prefix + "query_maximum_words"])
                    pixels = ids // (channels // size)
                    np.testing.assert_array_equal((pixels != pixels[:, :1]).any(axis=-1), saved[prefix + "mixed_spatial_group"])
                    runs = 1 + np.count_nonzero(early_scales[:, ids][..., 1:] != early_scales[:, ids][..., :-1], axis=-1)
                    np.testing.assert_array_equal(runs, saved[prefix + "early_scale_runs"])
                    for name, candidate in (
                        ("late_sse", np.float32(reference.astype(np.float32) * scales[..., None])),
                        ("early_requantized_sse", np.float32(recoded.astype(np.float32) * scales[..., None])),
                        ("early_independent_sse", early[:, ids, :].reshape(shape)),
                    ):
                        sse = np.square(candidate.astype(np.float64) - values.astype(np.float64)).sum(axis=-1)
                        np.testing.assert_array_equal(sse, saved[prefix + name])
                        assert float(sse.sum()) == row["sse"][name]
                    assert row["requantized_code_changes"] == int(expected.sum())
                    queries += reference.size
                    changes += int(expected.sum())
                atoms = maximum.size
                assert entry["storage"]["raw_bytes"] == words.nbytes
                assert entry["storage"]["carrier_bytes"] == atoms * (2 + size * 11 // 8)
                assert entry["storage"]["early_int8_bytes"] == words.size + 2 * atoms
                exponents = ((words & 0x7FFF) >> 7).astype(np.int32)
                span = exponents.max(axis=-1) - exponents.min(axis=-1)
                widths = np.array([value.bit_length() for value in range(257)])
                distinct = 1 + np.count_nonzero(np.diff(np.sort(exponents, axis=-1)), axis=-1)
                prices = np.stack((np.full(maximum.shape, 2 + 2 * size),
                                   2 + (size * (8 + widths[span]) + 7) // 8,
                                   2 + distinct + (size * (8 + widths[distinct - 1]) + 7) // 8), axis=-1)
                chosen = prices.min(axis=-1)
                np.testing.assert_array_equal(chosen, saved["lossless_bytes"])
                np.testing.assert_array_equal(prices.argmin(axis=-1), saved["lossless_modes"])
                assert int(chosen.sum()) == entry["storage"]["lossless_bytes"]
                for unit, formats in entry["independent_atom_aligned_storage_bytes"].items():
                    unit = int(unit)
                    for name, length in (("raw", 2 * size), ("carrier", 2 + size * 11 // 8),
                                         ("early8", size + 2)):
                        assert formats[name] == atoms * ((length + unit - 1) // unit * unit)
            batch, outputs, height, width = entry["output_shape"]
            assert border_counts(channels, outputs, height, width, batch) == entry["full_layer_scope"]
    print(json.dumps(dict(status="complete", operators=48, scalar_queries=queries,
                          carrier_code_changes=0, early_requantized_changes=changes,
                          no_producer_imports=True, full_saved_source_query_replay=True,
                          actual_bit_packing_replayed=False)))


if __name__ == "__main__":
    main()
