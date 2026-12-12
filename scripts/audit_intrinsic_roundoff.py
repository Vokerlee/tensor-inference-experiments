"""Replay every prefix and observation on a shared exact integer lattice.

No imports from the producer or its Fraction rounder. The audit verifies the
declared arithmetic model, not an actual hardware flag implementation.
"""

import argparse
from fractions import Fraction as F
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PARENT_SHA = "7121dc903acb6c452833a397d1d152af0947171280e40962a717f29fcf0b5465"


def binary(exponent):
    return F(1 << exponent) if exponent >= 0 else F(1, 1 << -exponent)


def decode(word):
    exponent, fraction = (word >> 23) & 255, word & ((1 << 23) - 1)
    assert exponent != 255
    mantissa = fraction + ((1 << 23) if exponent else 0)
    return (-mantissa if word >> 31 else mantissa), exponent - 150 if exponent else -149


def encode(value, base):
    if not value:
        return 0
    magnitude = abs(value)
    length = magnitude.bit_length()
    exponent = base + length - 1
    assert -126 <= exponent <= 127
    if length <= 24:
        significand = magnitude << (24 - length)
    else:
        assert magnitude % (1 << (length - 24)) == 0
        significand = magnitude >> (length - 24)
    return ((value < 0) << 31) | ((exponent + 127) << 23) | (significand - (1 << 23))


def rounded_integer(value, precision):
    shift = abs(value).bit_length() - precision
    if not value or shift <= 0:
        return value, shift, 0, 1, 0
    divisor = 1 << shift
    integer, remainder = divmod(abs(value), divisor)
    upward = int(2 * remainder > divisor or (2 * remainder == divisor and integer & 1))
    result = (integer + upward) * divisor
    return (-result if value < 0 else result), shift, remainder, divisor, upward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report_bytes = (args.directory / "report.json").read_bytes()
    report = json.loads(report_bytes)
    assert report["status"] == "complete" and report["parent"] == "2026-12-09-prefix-tie-mask"
    assert report["parent_sha256"] == PARENT_SHA
    assert report["no_operand_quantization_or_full_fma_certificate"] is True
    assert report["physical_counter_native_network_quality_energy_or_novelty_validated"] is False
    assert report["new_models_weights_sources_or_receiving_products"] is False
    assert report["precisions"] == [8, 11, 16] and report["budgets"] == ["1/200", "1/100", "1/50", "1/20"]
    assert report["trajectories"] == len(report["records"]) == 432 and report["updates"] == 110592
    for name, digest in report["source_sha256"].items():
        assert sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest
    folder = ROOT / "reports/statistics/2026-12-09-prefix-tie-mask"
    parent = (folder / "evidence.zip").read_bytes()
    assert sha256(parent).hexdigest() == PARENT_SHA
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["archive_sha256"] == PARENT_SHA
    with zipfile.ZipFile(io.BytesIO(parent)) as archive:
        assert set(archive.namelist()) == set(manifest["members"])
        assert all(sha256(archive.read(name)).hexdigest() == digest for name, digest in manifest["members"].items())
        assert json.loads(gzip.decompress(archive.read("checks/independent-audit.json.gz")))["status"] == "complete"
        payload = archive.read("gpu/inputs.npz")
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        words = archive["frozen_pv"]
    assert words.shape == (144, 256) and words.dtype == np.uint32
    raw = (args.directory / report["statistics"]).read_bytes()
    assert sha256(raw).hexdigest() == report["statistics_sha256"]
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    assert set(arrays) == {"states", "flags", "tail8", "sticky8", "unit_exponents"}
    assert arrays["states"].shape == (3, 144, 257) and arrays["states"].dtype == np.uint32
    for name in ("flags", "tail8", "sticky8", "unit_exponents"):
        assert arrays[name].shape == (3, 144, 256)
    summaries = {}
    checked = 0
    for row in range(144):
        decoded = [decode(int(word)) for word in words[row]]
        base = min((exponent for value, exponent in decoded if value), default=0)
        terms = [value << (exponent - base) if value else 0 for value, exponent in decoded]
        scale = binary(base)
        exact = sum(terms) * scale
        reference_integer = 0
        for value in terms:
            reference_integer = rounded_integer(reference_integer + value, 24)[0]
        reference = reference_integer * scale
        true_allowance = abs(reference - exact)
        allowance = F(256, (1 << 24) - 256) * 256 * max(map(abs, terms)) * scale
        assert true_allowance <= allowance
        for mode, precision in enumerate((8, 11, 16)):
            current = 0
            intervals = {bits: [F(0), F(0)] for bits in (0, 2, 4, 8)}
            half_ulp = F(0)
            assert arrays["states"][mode, row, 0] == 0
            for position, term in enumerate(terms):
                value = current + term
                current, shift, remainder, divisor, upward = rounded_integer(value, precision)
                assert arrays["states"][mode, row, position + 1] == encode(current, base)
                if value:
                    unit = base + shift
                    prefix2, sticky2 = divmod(4 * remainder, divisor)
                    flags = 2 * prefix2 + int(sticky2 != 0) + (upward << 4) + ((value < 0) << 5)
                    prefix8, sticky8 = divmod(256 * remainder, divisor)
                else:
                    unit, flags, prefix8, sticky8 = -32768, 64, 0, 0
                assert int(arrays["unit_exponents"][mode, row, position]) == unit
                assert int(arrays["flags"][mode, row, position]) == flags
                assert int(arrays["tail8"][mode, row, position]) == prefix8
                assert int(arrays["sticky8"][mode, row, position]) == int(sticky8 != 0)
                if remainder:
                    half_ulp += binary(unit - 1)
                    for bits, interval in intervals.items():
                        index, residual = divmod(remainder << bits, divisor)
                        lower, upper = F(index, 1 << bits), F(index + int(residual != 0), 1 << bits)
                        lower, upper = (max(lower, F(1, 2)), upper) if upward else (lower, min(upper, F(1, 2)))
                        endpoints = [(upward - edge) * binary(unit) * (-1 if value < 0 else 1) for edge in (lower, upper)]
                        interval[0] += min(endpoints)
                        interval[1] += max(endpoints)
                checked += 1
            candidate = current * scale
            actual = abs(candidate - reference) / abs(reference) if reference else None
            methods = {"half_ulp": (-half_ulp, half_ulp)} | {f"tail_{bits}": tuple(value) for bits, value in intervals.items()}
            expected = dict(row=row, precision=precision, exact=str(exact), reference=str(reference),
                            candidate=str(candidate), reference_error=str(true_allowance), reference_allowance=str(allowance),
                            actual_relative_error=None if actual is None else str(actual), methods={})
            for name, (lower, upper) in methods.items():
                assert lower <= candidate - exact <= upper
                radius = max(abs(lower), abs(upper))
                certified, oracle = [], []
                for epsilon in map(F, report["budgets"]):
                    outcomes = []
                    for extra in (allowance, true_allowance):
                        bound = radius + extra
                        outcomes.append(abs(candidate) > bound and bound <= epsilon * (abs(candidate) - bound))
                    certified.append(outcomes[0])
                    oracle.append(outcomes[1])
                    assert not outcomes[0] or actual is not None and actual <= epsilon
                expected["methods"][name] = dict(lower=str(lower), upper=str(upper), certified=certified,
                                                  oracle_reference_certified=oracle)
                record = summaries.setdefault(f"{precision}:{name}", dict(rows=0, certified=[0]*4, oracle_reference_certified=[0]*4, actual_safe=[0]*4))
                record["rows"] += 1
                for index, epsilon in enumerate(map(F, report["budgets"])):
                    record["certified"][index] += int(certified[index])
                    record["oracle_reference_certified"][index] += int(oracle[index])
                    record["actual_safe"][index] += int(actual is not None and actual <= epsilon)
            assert report["records"][row * 3 + mode] == expected
    assert checked == 110592 and summaries == report["summary"]
    audit = dict(status="passed", trajectories=432, updates=checked, methods=2160, budget_decisions=17280,
                 report_sha256=sha256(report_bytes).hexdigest(), statistics_sha256=sha256(raw).hexdigest(),
                 auditor_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                 method="Shared exact integer lattice with bit-length rounding and literal discarded-bit replay; no core/producer imports",
                 scope="Declared sum model and saved traces only; no physical monitor or neural quality validation")
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
