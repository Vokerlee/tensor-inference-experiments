"""Independent exact range, IEEE rounding and MMA fragment replay; no producers."""

from fractions import Fraction
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
from zipfile import ZipFile

import numpy as np


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def ieee(value):
    """Independent host-RNE plus adjacent-float directed rounding.

    Every tested rational fits binary64 exactly; assert that before using the
    host cast, rather than silently accepting a double-rounding approximation.
    """
    assert value > 0 and Fraction(float(value)) == value
    nearest = np.float32(float(value))
    exact_nearest = Fraction(float(nearest))
    below = np.nextafter(nearest, np.float32(-np.inf)) if exact_nearest > value else nearest
    above = np.nextafter(nearest, np.float32(np.inf)) if exact_nearest < value else nearest
    return dict(nearest_even=Fraction(float(nearest)), toward_zero=Fraction(float(below)),
                down=Fraction(float(below)), up=Fraction(float(above)))


def half_pair(word):
    return tuple(Fraction(value) for value in struct.unpack("<ee", struct.pack("<I", word)))


def reconstruct_fragments(row):
    """PTX m16n8k16 layout, reconstructed from retained launch registers."""
    left = np.empty((16, 16), dtype=object)
    right = np.empty((16, 8), dtype=object)
    filled_left = np.zeros(left.shape, bool)
    filled_right = np.zeros(right.shape, bool)
    for lane in range(32):
        group, within = divmod(lane, 4)
        pair = half_pair(row["packed_last"] if within == 3 else row["packed_full"])
        weight = half_pair(row["packed_weight"])
        for half in (0, 8):
            for index in (0, 1):
                left[group + half, 2 * within + index] = pair[index]
                left[group + half, 8 + 2 * within + index] = Fraction(0)
                filled_left[group + half, 2 * within + index] = True
                filled_left[group + half, 8 + 2 * within + index] = True
        for index in (0, 1):
            right[2 * within + index, group] = weight[index]
            right[8 + 2 * within + index, group] = Fraction(0)
            filled_right[2 * within + index, group] = True
            filled_right[8 + 2 * within + index, group] = True
    assert filled_left.all() and filled_right.all()
    for y in range(16):
        assert list(left[y, :8]) == list(map(Fraction, row["a"]))
    for x in range(8):
        assert list(right[:8, x]) == list(map(Fraction, row["b"]))
    c = Fraction(struct.unpack("<f", struct.pack("<I", row["accumulator_bits"]))[0])
    assert c == Fraction(row["c"])
    return left, right, c


def main():
    directory = Path(__file__).resolve().parent
    root = directory.parents[2]
    manifest = json.loads((directory / "manifest.json").read_text())
    raw = (directory / manifest["archive"]).read_bytes()
    assert sha(raw) == manifest["archive_sha256"]
    with ZipFile(BytesIO(raw)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        for name, metadata in manifest["members"].items():
            payload = archive.read(name)
            assert len(payload) == metadata["bytes"] and sha(payload) == metadata["sha256"]
        for name, expected in manifest["source_sha256"].items():
            assert sha((root / "scripts" / name).read_bytes()) == expected
        reports = {name: json.loads(archive.read(path)) for name, path in manifest["datasets"].items()}
        def arrays(name):
            report = reports[name]
            path = str(Path(manifest["datasets"][name]).parent / report.get("arrays", "outputs.npz"))
            return np.load(BytesIO(archive.read(path)), allow_pickle=False)
        assert all(report["status"] == "complete" for report in reports.values())
        width_cases = 0
        with arrays("bounds") as stored:
            for name, row in reports["bounds"]["formats"].items():
                fraction_bits = row["input_significand_bits"] - 1
                lower, upper = 2 ** fraction_bits, 2 ** (fraction_bits + 1) - 1
                boundary = 2 * lower * lower
                row_peaks = [2 * a * min(upper, (boundary - 1) // a) for a in range(lower, upper + 1)]
                np.testing.assert_array_equal(row_peaks, stored[name + "_row_maxima"])
                peak = Fraction(max(row_peaks), 2 * lower * lower)
                assert str(peak) == row["normalized_product_peak"]
                expected = []
                for guard in (0, 1):
                    p = 24 + guard
                    product = peak * 2 ** (p - 1)
                    assert product.denominator == 1
                    widths = []
                    for k in range(1, 1025):
                        total = k * product + (2 ** 24 - 1) * 2 ** guard
                        capacity, count = 2 ** p, 0
                        while total >= capacity:
                            capacity *= 2
                            count += 1
                        widths.append(count)
                        width_cases += 1
                    expected.append(widths)
                np.testing.assert_array_equal(expected, stored[name + "_extra_bits"])
        rejected = 0
        paired = reports["paired_math"]["records"]
        for row in paired:
            if row["status"] != "paired_separator":
                continue
            maximum = Fraction(2047, 1024)
            subtotal = (row["k"] - 1) * maximum * maximum + Fraction(2046, 1024) * maximum
            assert subtotal == Fraction(row["subtotal"])
            addends = list(map(Fraction, row["c"]))
            full = [ieee(subtotal + c)["toward_zero"] for c in addends]
            assert list(map(str, full)) == row["target_outputs"] and full[0] != full[1]
            for prediction in row["alternatives"]:
                intermediate = ieee(subtotal)[prediction["intermediate"]]
                pair = [ieee(intermediate + c)[prediction["final"]] for c in addends]
                assert list(map(str, pair)) == prediction["outputs"]
                assert pair[0] == pair[1] and pair != full
                rejected += 1
            assert subtotal.numerator.bit_length() == row["exact_intermediate_alias_precision"]
        assert rejected == 96
        cover = reports["query_count"]
        case = next(row for row in paired if row["k"] == 8)
        subtotal = Fraction(case["subtotal"])
        assert Fraction(cover["subtotal_ticks"], cover["grid_denominator"]) == subtotal
        assert cover["grid_denominator"] == 2 ** 23
        assert cover["c_range_ticks"] == [2 ** 23, 2 ** 24]
        assert cover["reference_spacing_ticks"] == 32 and cover["intermediate_spacing_ticks"] == 16
        assert 32 < subtotal + 1 and subtotal + 2 < 64
        # All three final arguments stay in the same binade. Advancing C by
        # 32 input ticks advances every rounded result by one output ulp, so
        # matching is exactly periodic. Build that period with the independent
        # IEEE reference, then compare EVERY retained mask byte.
        period = {"below_matches": [], "above_matches": []}
        for tick in range(32):
            c = 1 + Fraction(tick, 2 ** 23)
            reference = ieee(subtotal + c)["toward_zero"]
            period["below_matches"].append(ieee(ieee(subtotal)["down"] + c)["toward_zero"] == reference)
            period["above_matches"].append(ieee(ieee(subtotal)["up"] + c)["toward_zero"] == reference)
        with arrays("query_count") as stored:
            assert set(stored.files) == set(period)
            for name, bits in period.items():
                encoded = np.packbits(bits, bitorder="little")
                expected = np.tile(encoded, 2 ** 23 // 32)
                np.testing.assert_array_equal(stored[name], expected)
        totals = dict(c_values=2 ** 23, below_matches=sum(period["below_matches"]) * (2 ** 23 // 32),
                      above_matches=sum(period["above_matches"]) * (2 ** 23 // 32),
                      both_match=sum(a and b for a, b in zip(*period.values(), strict=True)) * (2 ** 23 // 32),
                      neither_matches=sum(not a and not b for a, b in zip(*period.values(), strict=True)) * (2 ** 23 // 32))
        assert totals == cover["totals"] and totals["neither_matches"] == 0
        with arrays("controls") as stored:
            output = stored["outputs"]
            assert output.shape == (36, 128)
            for index, row in enumerate(reports["controls"]["records"]):
                packed = row["packed_activation"]
                one = row["packed_one"]
                if row["format"] == "f16":
                    a, b = half_pair(packed), half_pair(one)
                else:
                    a = tuple(Fraction(struct.unpack("<f", struct.pack("<I", ((packed >> shift) & 65535) << 16))[0]) for shift in (0, 16))
                    b = tuple(Fraction(struct.unpack("<f", struct.pack("<I", ((one >> shift) & 65535) << 16))[0]) for shift in (0, 16))
                assert a[0] == a[1] == Fraction(row["activation"]) and b == (1, 1)
                c = Fraction(struct.unpack("<f", struct.pack("<I", row["accumulator_bits"]))[0])
                exact = row["active_products"] * a[0] + c
                expected = struct.unpack("<I", struct.pack("<f", float(exact)))[0]
                assert np.all(output[index].view(np.uint32) == expected)
        with arrays("paired_native") as stored:
            output = stored["outputs"]
            assert output.shape == (3, 128)
            for index, row in enumerate(reports["paired_native"]["records"]):
                left, right, c = reconstruct_fragments(row)
                for y in range(16):
                    for x in range(8):
                        exact = sum(left[y, k] * right[k, x] for k in range(16)) + c
                        expected = ieee(exact)["toward_zero"]
                        word = struct.unpack("<I", struct.pack("<f", float(expected)))[0]
                        assert np.all(output[index].view(np.uint32) == word)
                assert Fraction(row["full"]) == expected
            assert output[1, 0] != output[2, 0]
        for first, second, prefix in (("bounds", "original_bounds", None),
                                      ("controls", "original_controls", None),
                                      ("controls", "first_public_controls", None),
                                      ("paired_native", "original_paired_v2", None),
                                      ("paired_native", "first_public_paired_native", None),
                                      ("paired_native", "original_paired_v1", 2)):
            with arrays(first) as left, arrays(second) as right:
                assert left.files == right.files
                for name in left.files:
                    np.testing.assert_array_equal(left[name][:prefix] if prefix else left[name], right[name])
    print(json.dumps(dict(status="complete", members=len(manifest["members"]), width_cases=width_cases,
                          rejected_rounding_model_pairs=rejected, native_words=4992,
                          single_query_c_values=2 ** 23,
                          source_sha256=sha(Path(__file__).read_bytes()), archive_sha256=manifest["archive_sha256"])))


if __name__ == "__main__":
    main()
