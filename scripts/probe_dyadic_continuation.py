"""Preserve a fixed finite continuation check without models or weights."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import struct

from dyadic_continuation import encode, nearest, query, recode
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]
LEVELS = tuple(range(9))
LIMITS = (1, 7, 127)
ROW = struct.Struct("<BhbbB9b9b9B")
SOURCES = (
    "dyadic_continuation.py", "probe_dyadic_continuation.py",
    "audit_dyadic_continuation.py", "sana_prefix_source.py",
    "experiment_evidence.py", "array_evidence_audit.py", "research_log_capsule.py",
)


def canonical_ratios():
    yield 0, 0, 0
    for magnitude in range(1, 256, 2):
        for exponent in range(-255, 7):
            if magnitude * (1 << max(exponent, 0)) > 127 * (1 << max(-exponent, 0)):
                continue
            for sign in (-1, 1):
                yield magnitude, exponent, sign


def ratio(magnitude, exponent, sign):
    return sign * magnitude * (1 << max(exponent, 0)), 1 << max(-exponent, 0)


def row_record(magnitude, exponent, sign):
    numerator, denominator = ratio(magnitude, exponent, sign)
    state = encode(numerator, denominator)
    queries = [query(state, level) for level in LEVELS]
    updates = [recode(state, level) for level in LEVELS]
    return (magnitude, exponent, sign, state.code, state.bit, *queries,
            *(updated.code for updated in updates), *(updated.bit for updated in updates))


def controls():
    values = [(0, 1)]
    for sign in (-1, 1):
        for code in range(1, 65):
            offset, denominator = (1, 4) if code < 64 else (1, 2)
            for direction in (-1, 1):
                values.append((sign * (code * denominator + direction * offset), denominator))
    certificate = []
    for numerator, denominator in values:
        value = numerator / denominator  # These small dyadics are exactly binary64/32.
        word = struct.unpack("<I", struct.pack("<f", value))[0]
        if word & 0xFFFF:
            raise ValueError("a certificate source is not exact BF16")
        state = encode(numerator, denominator)
        certificate.append(dict(source=[numerator, denominator], bf16_word=word >> 16,
                                code=state.code, bit=state.bit,
                                queries=[query(state, h) for h in LEVELS]))
    if len({tuple(row["queries"]) for row in certificate}) != 257:
        raise ValueError("the fixed scalar lower certificate lost a signature")

    doubled = []
    for numerator in (3, 5):
        state = encode(numerator, 4)
        doubled.append(dict(source=[numerator, 4], code=state.code, bit=state.bit,
                            plain=nearest(state.code, 2), direct=nearest(numerator, 8),
                            retained=query(state, 1)))
    arbitrary = []
    for numerator, denominator in ((15, 4), (17, 4), (9, 2)):
        state = encode(numerator, denominator)
        arbitrary.append(dict(source=[numerator, denominator], code=state.code, bit=state.bit,
                              step8=nearest(numerator, 8 * denominator),
                              step380over127=nearest(127 * numerator, 380 * denominator)))
    clipped = []
    for source in (3, 7, 15):
        state = encode(source, 1)
        clipped.append(dict(source=source, clipped=query(state, 1, 1),
                            step8=query(state, 3), step16=query(state, 4)))

    import numpy as np
    from sana_prefix_source import quantize

    mixing = []
    for bits, anchor in ((4, 8), (8, 128)):
        for payload in (0, .75):
            source = np.zeros((1, 32, 1, 1), dtype=np.float32)
            source[0, :3, 0, 0] = (payload, payload, anchor)
            reconstructed, exponents = quantize(source, bits)
            codes = np.ldexp(reconstructed, -exponents[:, None]).astype(np.int32)
            states = [encode(int(value * 4), 8) for value in source.reshape(32).tolist()]
            mixing.append(dict(bits=bits, original_words=source.reshape(32).view(np.uint32).tolist(),
                               reconstructed_words=reconstructed.reshape(32).view(np.uint32).tolist(),
                               exponents=exponents.reshape(-1).tolist(), codes=codes.reshape(32).tolist(),
                               retained_codes=[state.code for state in states],
                               retained_bits=[state.bit for state in states],
                               sum_source=[int(8 * payload), 4],
                               sum_then_step2=nearest(int(8 * payload), 8)))
    return dict(certificate=certificate, double_rounding=doubled, arbitrary_scale=arbitrary,
                clipped_overwrite=clipped, mixing=mixing)


def write_table(path):
    summary = dict(rows=0, zero_code_rows=0, fine_ties=0,
                   plain_mismatches_by_level=[0] * 9,
                   unclipped_queries=0, clipped_queries=0, updated_queries=0)
    digest = sha256()
    with path.open("xb") as stream:
        for magnitude, exponent, sign in canonical_ratios():
            numerator, denominator = ratio(magnitude, exponent, sign)
            state = encode(numerator, denominator)
            record = row_record(magnitude, exponent, sign)
            direct = [nearest(numerator, denominator << h) for h in LEVELS]
            if list(record[5:14]) != direct:
                raise ValueError("retained query differs from original-source quantization")
            for level in LEVELS:
                summary["plain_mismatches_by_level"][level] += int(
                    nearest(state.code, 1 << level) != direct[level])
                for limit in LIMITS:
                    expected = max(-limit, min(limit, direct[level]))
                    if query(state, level, limit) != expected:
                        raise ValueError("clipped query differs")
                    summary["clipped_queries"] += 1
                updated = recode(state, level)
                for future in range(9 - level):
                    if query(updated, future) != direct[level + future]:
                        raise ValueError("unclipped recoding lost a future query")
                    summary["updated_queries"] += 1
            packed = ROW.pack(*record)
            stream.write(packed)
            digest.update(packed)
            summary["rows"] += 1
            summary["zero_code_rows"] += int(state.code == 0)
            summary["fine_ties"] += int(2 * abs(numerator - state.code * denominator) == denominator)
            summary["unclipped_queries"] += 9
    return dict(file=path.name, bytes=path.stat().st_size, sha256=digest.hexdigest(),
                struct=ROW.format, row_bytes=ROW.size, order="zero, odd M, ascending k, negative then positive",
                fields=["M", "k", "sign", "n", "b", "queries[h=0..8]",
                        "unclipped_update_codes[h=0..8]", "update_bits[h=0..8]"],
                summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    directory = parser.parse_args().output
    directory.resolve().relative_to(ROOT / "results")
    directory.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, status="running", python=platform.python_version(),
                  provenance=source_provenance(ROOT, SOURCES),
                  contract=dict(initial_limit=127, initial_clipping=False,
                                M="odd 1..255", k=[-255, 6], maximum_ratio=127,
                                future_levels=list(LEVELS), clipping_limits=list(LIMITS),
                                primary_arithmetic="exact integer/dyadic offline oracle",
                                canonical_family="superset of BF16/current-POT normalizations",
                                update_is_unclipped=True, models=False, weights=False,
                                hardware_timing=False, energy=False, neural_quality=False,
                                whole_block_partition_theorem_verified=False))
    save_report(directory / "report.json", report)
    report["table"] = write_table(directory / "states.bin")
    report["controls"] = controls()
    report["status"] = "complete"
    save_report(directory / "report.json", report)
    print(json.dumps(report["table"]["summary"]), flush=True)


if __name__ == "__main__":
    main()
