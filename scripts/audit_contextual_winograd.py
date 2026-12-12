"""Independent rational/bit replay of the finite continuation report.

No producer, NumPy, source-codec or floating-transform implementation is imported.
Only normal finite binary values are needed by the fixed protocol.
"""

import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
T = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
LAST = {"below": F(1, 2) - F(1, 512), "boundary": F(1, 2), "above": F(1, 2) + F(1, 256)}


def power(exponent):
    return F(2**exponent) if exponent >= 0 else F(1, 2**-exponent)


def exponent(value):
    result = value.numerator.bit_length() - value.denominator.bit_length()
    return result - (value < power(result))


def rounded(value, precision):
    value = F(value)
    if not value:
        return value
    exp = exponent(abs(value))
    if precision not in (8, 24) or not -126 <= exp <= 127:
        raise ValueError("unsupported precision or nonnormal oracle operand")
    step = power(exp - precision + 1)
    return round(value / step) * step


def word(value):
    value = F(value)
    if not value:
        return 0
    exp = exponent(abs(value))
    mantissa = abs(value) / power(exp - 23)
    if mantissa.denominator != 1 or not 2**23 <= mantissa < 2**24:
        raise ValueError("exact binary32 value required")
    return ((value < 0) << 31) | ((exp + 127) << 23) | (int(mantissa) - 2**23)


def product(left, right, precision):
    output = []
    for row in left:
        result_row = []
        for column in zip(*right):
            total = F(0)
            for a, b in zip(row, column):
                total = rounded(total + rounded(a * b, precision), precision)
            result_row.append(total)
        output.append(result_row)
    return output


def transformed(tile, precision):
    return product(product(T, tile, precision), tuple(zip(*T)), precision)


def quantized(tile):
    values = [value for row in tile for value in row]
    maximum = max(map(abs, values))
    scale = rounded(maximum / 127, 24)
    ratios = [rounded(value / scale, 24) if scale else F(0) for value in values]
    return {
        "words": [word(value) for value in values], "scale_word": word(scale),
        "ratio_words": [word(value) for value in ratios],
        "codes": [min(127, max(-127, round(value))) for value in ratios],
    }


def stimulus(k, last, sign):
    values = [F(1), F(0), sign * power(-k), LAST[last]]
    return [[value, F(0), F(0), F(0)] for value in values]


def codec_check(source, payload_hex, maximum, decoded):
    absolute = [value & 0x7FFF for value in source]
    assert maximum == max(absolute)
    origin = max(maximum - 1023, 0)
    codes = [max(value - origin, 0) * (-1 if raw & 0x8000 else 1)
             for value, raw in zip(absolute, source)]
    packed = sum((value & 2047) << (11 * i) for i, value in enumerate(codes))
    payload = bytes.fromhex(payload_hex)
    assert payload == packed.to_bytes(22, "little")
    reconstructed = []
    for i in range(16):
        code = (int.from_bytes(payload, "little") >> (11 * i)) & 2047
        signed = code if code < 1024 else code - 2048
        assert signed != -1024
        reconstructed.append((origin + abs(signed) | (0x8000 if signed < 0 else 0)) if signed else 0)
    assert reconstructed == decoded


def audit(report):
    assert report["status"] == "complete" and report["schema"] == "contextual-winograd-v1"
    expected = {(k, last, sign) for k in range(8, 27) for last in LAST for sign in (-1, 1)}
    rows = report["rows"]
    keys = [(row["k"], row["last"], row["sign"]) for row in rows]
    assert len(keys) == len(expected) and set(keys) == expected
    indexed = {}
    for row in rows:
        k, last, sign = row["k"], row["last"], row["sign"]
        tile = stimulus(k, last, sign)
        source = [word(value) >> 16 for values in tile for value in values]
        assert source == row["source_words"]
        codec_check(source, row["payload_hex"], row["maximum_word"], row["decoded_words"])
        # Every discarded coordinate is analytically zero for scales >= 1/127.
        base = [[F(0) if abs(value) <= F(1, 254) else value for value in values] for values in tile]
        assert [word(value) >> 16 for values in base for value in values] == row["decoded_words"]
        assert row["source_query"] == quantized(tile)
        assert row["decoded_query"] == quantized(base)
        assert row["source_query"]["codes"] == row["decoded_query"]["codes"]
        for view, values in [("raw", tile), ("base", base)]:
            for name, precision in [("fp32", 24), ("bf16", 8)]:
                assert row["outputs"][view + "_" + name] == quantized(transformed(values, precision)), (k, last, sign, view, name)
        indexed[k, last, sign] = row
    summary = {}
    for last in LAST:
        table = []
        for k in range(8, 27):
            minus, plus = indexed[k, last, -1], indexed[k, last, 1]
            assert (minus["payload_hex"], minus["maximum_word"]) == (plus["payload_hex"], plus["maximum_word"])
            item = {"k": k}
            for name in ("fp32", "bf16"):
                raw_m, raw_p = [row["outputs"]["raw_" + name]["codes"] for row in (minus, plus)]
                base_m, base_p = [row["outputs"]["base_" + name]["codes"] for row in (minus, plus)]
                assert base_m == base_p
                item[name] = {"raw_pair_differs": raw_m != raw_p,
                              "last_codes_minus_plus": [raw_m[12], raw_p[12]],
                              "raw_base_mismatches_minus_plus": [sum(a != b for a, b in zip(raw, base))
                                                                 for raw, base in [(raw_m, base_m), (raw_p, base_p)]]}
            if last == "boundary" and 10 <= k <= 20:
                assert item["fp32"]["last_codes_minus_plus"] == [-63, -64]
                assert not item["bf16"]["raw_pair_differs"]
            table.append(item)
        summary[last] = table
    return {"status": "complete", "rows": len(rows), "source_collisions": 57,
            "exact_output_readbacks": len(rows) * 4, "all_cases": summary,
            "scope": "Fixed constructed compatibility cases; no neural/hardware performance inference"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    report = json.loads((directory / "report.json").read_text())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    assert report["source"]["experiments"] == {"commit": revision, "dirty": False}
    for name, expected in report["source"]["source_sha256"].items():
        assert Path(name).name == name
        assert hashlib.sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == expected
    summary = audit(report)
    (directory / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "all_cases"}))


if __name__ == "__main__":
    main()
