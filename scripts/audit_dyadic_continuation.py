"""Independent exact-Fraction replay; imports no continuation implementation."""

import argparse
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

from experiment_evidence import save_report


ROOT = Path(__file__).resolve().parents[1]
WIRE = struct.Struct("<BhbbB9b9b9B")


def require(condition, message):
    if not condition:
        raise ValueError(message)


@cache
def power(exponent):
    return F(2) ** exponent


def expected_bit(value, code):
    if not code:
        return 0
    scale = 2
    while code % scale == 0:
        scale *= 2
    lower = code // scale
    result = round(value / scale) - lower
    require(result in (0, 1), "invalid reference midpoint class")
    return result


def representative(code, bit):
    if not code:
        require(bit == 0, "zero has a noncanonical bit")
        return F(0)
    require(bit in (0, 1), "nonbinary continuation bit")
    return F(code) + (F(1, 4) if bit else -F(1, 4))


def expected_inputs():
    yield 0, 0, 0
    for magnitude in range(1, 256):
        if magnitude % 2 == 0:
            continue
        for exponent in range(-255, 7):
            if F(magnitude) * power(exponent) <= 127:
                yield magnitude, exponent, -1
                yield magnitude, exponent, 1


def verify_row(record):
    magnitude, exponent, sign, code, bit = record[:5]
    require((magnitude, exponent, sign) == (0, 0, 0) or (
        1 <= magnitude <= 255 and magnitude % 2 == 1 and
        -255 <= exponent <= 6 and sign in (-1, 1)), "invalid canonical source")
    value = F(sign * magnitude) * power(exponent)
    require(abs(value) <= 127, "initial clipping is outside the domain")
    require(code == round(value), "incorrect initial nearest-even code")
    require(bit == expected_bit(value, code), "incorrect midpoint class")
    direct = [round(value / power(level)) for level in range(9)]
    require(list(record[5:14]) == direct, "incorrect retained query words")
    decoded = representative(code, bit)
    require([round(decoded / power(h)) for h in range(9)] == direct,
            "state does not preserve the source queries")
    for level in range(9):
        updated, updated_bit = record[14 + level], record[23 + level]
        scaled = value / power(level)
        require(updated == round(scaled), "incorrect unclipped update word")
        require(updated_bit == expected_bit(scaled, updated), "incorrect updated midpoint class")
        updated_source = representative(updated, updated_bit)
        for further in range(9 - level):
            require(round(updated_source / power(further)) == direct[level + further],
                    "updated state loses a further query")
    return dict(zero=int(code == 0), tie=int(abs(value - code) == F(1, 2)),
                mismatches=[int(round(F(code) / power(h)) != direct[h]) for h in range(9)])


def verify_table(metadata, data):
    require(metadata["struct"] == WIRE.format and metadata["row_bytes"] == WIRE.size,
            "changed wire layout")
    require(metadata["bytes"] == len(data) and sha256(data).hexdigest() == metadata["sha256"],
            "changed table bytes")
    require(len(data) % WIRE.size == 0, "partial evidence row")
    records = WIRE.iter_unpack(data)
    totals = dict(rows=0, zero_code_rows=0, fine_ties=0,
                  plain_mismatches_by_level=[0] * 9,
                  unclipped_queries=0, clipped_queries=0, updated_queries=0)
    for source in expected_inputs():
        record = next(records, None)
        require(record is not None and record[:3] == source, "missing or reordered canonical source")
        result = verify_row(record)
        totals["rows"] += 1
        totals["zero_code_rows"] += result["zero"]
        totals["fine_ties"] += result["tie"]
        totals["unclipped_queries"] += 9
        totals["clipped_queries"] += 27
        totals["updated_queries"] += 45
        for h, wrong in enumerate(result["mismatches"]):
            totals["plain_mismatches_by_level"][h] += wrong
        for h in range(9):
            expected = round(F(source[2] * source[0]) * power(source[1] - h))
            for bound in (1, 7, 127):
                require(max(-bound, min(bound, record[5 + h])) ==
                        max(-bound, min(bound, expected)), "clipping regeneration differs")
    require(next(records, None) is None, "extra evidence rows")
    require(totals == metadata["summary"], "changed complete coverage or mismatch counts")
    return totals


def word32(value):
    value = F(value)
    if not value:
        return 0
    sign = int(value < 0) << 31
    value = abs(value)
    exponent = 0
    while value < power(exponent):
        exponent -= 1
    while value >= power(exponent + 1):
        exponent += 1
    significand = value / power(exponent - 23)
    require(significand.denominator == 1 and -126 <= exponent <= 127,
            "control is outside exact normal binary32")
    return sign | ((exponent + 127) << 23) | (int(significand) - (1 << 23))


def expected_controls():
    certificate = []
    values = [F(0)]
    for sign in (-1, 1):
        for center in range(1, 65):
            radius = F(1, 4) if center < 64 else F(1, 2)
            values.extend((sign * (center - radius), sign * (center + radius)))
    for value in values:
        raw = word32(value)
        require(raw & 65535 == 0, "certificate value is not BF16")
        code = round(value)
        certificate.append(dict(source=[value.numerator, value.denominator], bf16_word=raw >> 16,
                                code=code, bit=expected_bit(value, code),
                                queries=[round(value / power(h)) for h in range(9)]))
    doubled = [dict(source=[n, 4], code=round(F(n, 4)),
                    bit=expected_bit(F(n, 4), round(F(n, 4))),
                    plain=round(F(round(F(n, 4)), 2)), direct=round(F(n, 8)),
                    retained=round(F(n, 8))) for n in (3, 5)]
    arbitrary = []
    for value in (F(15, 4), F(17, 4), F(9, 2)):
        code = round(value)
        arbitrary.append(dict(source=[value.numerator, value.denominator], code=code,
                              bit=expected_bit(value, code), step8=round(value / 8),
                              step380over127=round(value * F(127, 380))))
    clipped = [dict(source=n, clipped=min(1, round(F(n, 2))),
                    step8=round(F(n, 8)), step16=round(F(n, 16))) for n in (3, 7, 15)]
    mixing = []
    for bits, anchor in ((4, 8), (8, 128)):
        for payload in (F(0), F(3, 4)):
            values = [payload, payload, F(anchor)] + [F(0)] * 29
            maximum = max(values)
            limit, exponent = 2 ** (bits - 1) - 1, 0
            while maximum > limit * power(exponent):
                exponent += 1
            while maximum <= limit * power(exponent - 1):
                exponent -= 1
            codes = [round(value / power(exponent)) for value in values]
            states = [round(value / 2) for value in values]
            mixing.append(dict(bits=bits, original_words=list(map(word32, values)),
                               reconstructed_words=[word32(code * power(exponent)) for code in codes],
                               exponents=[exponent], codes=codes, retained_codes=states,
                               retained_bits=[expected_bit(value / 2, code)
                                              for value, code in zip(values, states, strict=True)],
                               sum_source=[0 if payload == 0 else 6, 4],
                               sum_then_step2=round(payload)))
    return dict(certificate=certificate, double_rounding=doubled, arbitrary_scale=arbitrary,
                clipped_overwrite=clipped, mixing=mixing)


def verify_controls(controls):
    require(controls == expected_controls(), "changed certificate or negative controls")
    signatures = {tuple(row["queries"]) for row in controls["certificate"]}
    require(len(signatures) == 257, "scalar lower-bound certificate lost a class")
    arbitrary = controls["arbitrary_scale"]
    require((arbitrary[1]["code"], arbitrary[1]["bit"]) ==
            (arbitrary[2]["code"], arbitrary[2]["bit"]), "arbitrary-scale collision disappeared")
    require(arbitrary[1]["step380over127"] != arbitrary[2]["step380over127"],
            "non-dyadic escape disappeared")
    return dict(certificate_classes=257, double_rounding_controls=2,
                arbitrary_scale_controls=3, clipped_overwrite_controls=3, mixing_controls=4)


def audit(directory):
    report = json.loads((directory / "report.json").read_text())
    require(report["schema"] == 1 and report["status"] == "complete", "incomplete evidence")
    expected_contract = dict(initial_limit=127, initial_clipping=False,
        M="odd 1..255", k=[-255, 6], maximum_ratio=127, future_levels=list(range(9)),
        clipping_limits=[1, 7, 127], primary_arithmetic="exact integer/dyadic offline oracle",
        canonical_family="superset of BF16/current-POT normalizations", update_is_unclipped=True,
        models=False, weights=False, hardware_timing=False, energy=False, neural_quality=False,
        whole_block_partition_theorem_verified=False)
    require(report["contract"] == expected_contract, "changed scientific contract")
    provenance = report["provenance"]
    require(provenance["experiments"]["dirty"] is False and
            provenance["experiments"]["commit"] == subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "changed source revision")
    for name, digest in provenance["source_sha256"].items():
        require(Path(name).name == name and sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest,
                "changed source bytes")
    require(report["table"]["file"] == "states.bin", "unexpected evidence member")
    totals = verify_table(report["table"], (directory / "states.bin").read_bytes())
    controls = verify_controls(report["controls"])
    result = dict(status="complete", algorithm="independent Fraction and representative-cell replay",
                  table_sha256=report["table"]["sha256"], coverage=totals, controls=controls,
                  producer_rounding_imported=False, hardware_or_neural_result=False)
    save_report(directory / "audit.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
