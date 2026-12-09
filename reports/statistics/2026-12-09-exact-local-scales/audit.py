"""Independent saved-source replay; no experiment producer imports."""

from fractions import Fraction
from functools import reduce
import hashlib
from io import BytesIO
import json
from math import gcd
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pot_scale(maximum):
    ideal = np.where(maximum > 0, maximum.astype(np.float64) / 127, 1.)
    mantissa, exponent = np.frexp(ideal)
    exponent -= mantissa == .5
    return np.ldexp(np.ones_like(maximum), exponent).astype(np.float32), exponent


def quantize(values, scales):
    result = np.zeros_like(values)
    np.divide(values, scales[..., None], out=result, where=scales[..., None] != 0)
    return np.clip(np.rint(result), -127, 127).astype(np.int16)


def integer_peak(scales, codes):
    # Normalize each actual coefficient GCD as its own rational before combining.
    active = [(Fraction(float(s)) * int(np.gcd.reduce(np.abs(q))),
               Fraction(float(s)) * int(np.max(np.abs(q))))
              for s, q in zip(scales, codes, strict=True) if np.any(q)]
    if not active:
        return 0
    denominator = max(value.denominator for pair in active for value in pair)
    values = [(int(unit * denominator), int(peak * denominator)) for unit, peak in active]
    unit = reduce(gcd, (value for value, _ in values))
    return max(peak for _, peak in values) // unit


def exhaustive_interval_dp(scales, codes):
    size = len(scales)
    cost = [0] + [size + 1] * size
    for stop in range(1, size + 1):
        for start in range(stop):
            peak = integer_peak(scales[start:stop], codes[start:stop])
            if peak <= 127:
                cost[stop] = min(cost[stop], cost[start] + int(peak != 0))
    return cost[-1]


def main():
    directory = Path(__file__).resolve().parent
    root = directory.parents[2]
    manifest = json.loads((directory / "manifest.json").read_text())
    raw = (directory / "evidence.zip").read_bytes()
    assert sha(raw) == manifest["archive_sha256"]
    queried = 0
    with ZipFile(BytesIO(raw)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        for name, metadata in manifest["members"].items():
            data = archive.read(name)
            assert len(data) == metadata["bytes"] and sha(data) == metadata["sha256"]
        report = json.loads(archive.read("report.json"))
        assert report["status"] == "complete" and len(report["operators"]) == 48
        for entry in report["operators"]:
            source = root / entry["source"]
            assert sha(source.read_bytes()) == entry["source_sha256"]
            with np.load(source, allow_pickle=False) as data:
                patches = data["patches"]
            channels = patches.shape[1]
            size = gcd(channels, 256)
            values = patches.transpose(0, 2, 3, 1).reshape(len(patches), -1, size)
            maximum = np.max(np.abs(values), axis=-1)
            linear_scales = np.float32(maximum / np.float32(127))
            pot_scales, fine_exponent = pot_scale(maximum)
            linear_codes = quantize(values, linear_scales)
            pot_codes = quantize(values, pot_scales)
            grid = np.arange(36 * channels // size).reshape(6, 6, channels // size)
            windows = np.stack([grid[y:y + 3, x:x + 3].ravel()
                                for y in range(4) for x in range(4)])
            raw_arrays = archive.read(entry["arrays"])
            assert sha(raw_arrays) == entry["sha256"]
            with np.load(BytesIO(raw_arrays), allow_pickle=False) as data:
                words = (maximum.view(np.uint32) >> 16).astype(np.uint16)
                np.testing.assert_array_equal(words, data["source_maximum_words"])
                for group in entry["groups"]:
                    number = group["group"]
                    prefix = f"g{number}_"
                    ids = windows[:, number * (256 // size):(number + 1) * (256 // size)]
                    source_values = values[:, ids, :].reshape(len(patches), 16, -1)
                    query_max = np.max(np.abs(source_values), axis=-1)
                    step, exponent = pot_scale(query_max)
                    reference = quantize(source_values, step)
                    linear_step = np.float32(query_max / np.float32(127))
                    linear_late = quantize(source_values, linear_step)
                    selected = pot_codes[:, ids, :]
                    shift = exponent[..., None] - fine_exponent[:, ids]
                    shift = np.where(maximum[:, ids] > 0, shift, 0)
                    assert not np.any(shift < 0)
                    shift = np.clip(shift, 0, 8)
                    q = selected.astype(np.int32)
                    base = q >> shift[..., None]
                    remainder = q - (base << shift[..., None])
                    half = 1 << (np.maximum(shift, 1) - 1)
                    fine_value = values[:, ids, :].astype(np.float64) / pot_scales[:, ids, None]
                    lowbit = q & (-q)
                    side = (fine_value > q) | ((fine_value == q) & ((q & (lowbit << 1)) != 0))
                    restored = base + ((shift[..., None] > 0) & ((remainder > half[..., None])
                        | ((remainder == half[..., None]) & side)))
                    np.testing.assert_array_equal(restored.reshape(reference.shape), reference)
                    plain = np.rint(np.ldexp(selected.astype(np.float64), -shift[..., None])).astype(np.int16).reshape(reference.shape)
                    np.testing.assert_array_equal(np.count_nonzero(plain != reference, axis=-1), data[prefix + "pot_plain_early_changes"])
                    assert not np.any(data[prefix + "pot_continuation_changes"])
                    reconstructions = (
                        ("late_pot_sse", np.float32(reference.astype(np.float32) * step[..., None])),
                        ("late_linear_sse", np.float32(linear_late.astype(np.float32) * linear_step[..., None])),
                        ("early_pot_sse", np.float32(selected.astype(np.float32) * pot_scales[:, ids, None]).reshape(reference.shape)),
                    )
                    for name, candidate in reconstructions:
                        error = np.square(candidate.astype(np.float64) - source_values.astype(np.float64)).sum(axis=-1)
                        np.testing.assert_array_equal(error, data[prefix + name])
                        # Same entries can sum differently in C/F memory order.
                        # The historical total uses the layout retained in NPZ.
                        order = "F" if data[prefix + name].flags.f_contiguous else "C"
                        ordered = np.array(error, order=order, copy=True)
                        assert ordered.strides == data[prefix + name].strides
                        assert float(ordered.sum()) == group["totals"][name]
                    for name, scales, codes in (("linear", linear_scales, linear_codes), ("pot", pot_scales, pot_codes)):
                        for sample in range(len(patches)):
                            for window, atoms in enumerate(ids):
                                s, q = scales[sample, atoms], codes[sample, atoms]
                                peak = integer_peak(s, q)
                                width = 0 if not peak else peak.bit_length() + 1
                                assert width == data[prefix + name + "_minimum_signed_bits"][sample, window]
                                assert exhaustive_interval_dp(s, q) == data[prefix + name + "_minimum_contiguous_parts"][sample, window]
                                active = s[np.any(q != 0, axis=-1)]
                                runs = 1 + np.count_nonzero(active[1:] != active[:-1]) if len(active) else 0
                                assert runs == data[prefix + name + "_active_scale_runs"][sample, window]
                    queried += reference.size
                atoms = maximum.size
                assert entry["source_pot9_payload_bytes"] == values.size * 9 // 8 + atoms * 2
                assert entry["source_early8_payload_bytes"] == values.size + atoms * 2
                assert entry["source_window11_payload_bytes"] == values.size * 11 // 8 + atoms * 2
    print(json.dumps(dict(status="complete", operators=48, scalar_queries=queried,
                          exact_interval_dp=True, no_producer_imports=True,
                          independent_pot_recode=True, source_reconstruction_only=True)))


if __name__ == "__main__":
    main()
