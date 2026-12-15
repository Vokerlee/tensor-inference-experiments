"""Independent exact auditor: no import of the candidate implementation."""

import argparse
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
import resource
import struct
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/receiver-certified-rounding-20261216/protocol.json"
PROTOCOL_SHA = "4867a67b903a2b1a00aaf878c6752b291ec32b2618d6c33ac3c859fb043d62d7"
BASES = (F(0), F(1, 64), F(1, 32), F(1, 16), F(1, 8), F(1, 4), F(1, 2),
         F(1), F(2), F(4), F(8), F(16), F(32), F(64), F(128), F(256))
E4 = tuple(base + F(k) * (F(1, 512) if row < 2 else F(2) ** (row - 10))
           for row, base in enumerate(BASES) for k in range(7 if row == 15 else 8))


def decode(code):
    value = E4[code & 127]
    return -value if code & 128 else value


@lru_cache(maxsize=4096)
def cell(word, scale):
    sign = -1 if word & 32768 else 1
    exponent, mantissa = (word >> 7) & 255, word & 127
    if exponent == 255:
        return None
    value = F(mantissa) * F(2) ** -133 if exponent == 0 else F(128 + mantissa) * F(2) ** (exponent - 134)
    if value / scale > 448:
        return None
    source = sign * value
    magnitude = value / scale
    nearest = min(range(127), key=lambda code: (abs(E4[code] - magnitude), code % 2))
    rn = nearest + (128 if sign < 0 else 0)
    normalized = float(magnitude) * sign
    native_word = struct.unpack(">I", struct.pack(">f", normalized))[0]
    assert F(struct.unpack(">f", struct.pack(">I", native_word))[0]) == source / scale
    if E4[nearest] == magnitude:
        return source, rn, None, F(0), F(0), native_word
    lower = max(code for code in range(127) if E4[code] < magnitude)
    upper = min(code for code in range(127) if E4[code] > magnitude)
    other = (upper if nearest == lower else lower) + (128 if sign < 0 else 0)
    return source, rn, other, abs(decode(rn) * scale - source), (E4[upper] - E4[lower]) * scale, native_word


def bound(delta, gap, h, g, n, size):
    return h * (delta - gap * F(n, size)) ** 2 + g * gap ** 2 * F(n * (size - n), size ** 2)


def optimal_count(delta, gap, h, g, size):
    """Find the first nonnegative forward difference, without the vertex rule."""
    if not gap or h == g:
        return 0
    linear = size * (g - 2 * h * delta / gap)
    left, right = 0, size
    while left < right:
        middle = (left + right) // 2
        if (h - g) * (2 * middle + 1) + linear >= 0:
            right = middle
        else:
            left = middle + 1
    return left


def nearest_count(value):
    integer, rest = divmod(value.numerator, value.denominator)
    return integer + int(2 * rest > value.denominator or
                         (2 * rest == value.denominator and integer % 2 == 1))


def expected_scalar(word, scale, rho, bits):
    expected = {"kind": "scalar", "word": word, "scale": str(scale), "rho": str(rho), "bits": bits}
    native = cell(word, scale)
    if native is None:
        return dict(expected, status="guard")
    _, rn, other, delta, gap, fp32 = native
    size = 1 << bits
    n = optimal_count(delta, gap, rho, F(1), size)
    sr = nearest_count(size * delta / gap) if gap else 0
    values = {"bound": bound(delta, gap, rho, F(1), n, size),
              "rn_bound": bound(delta, gap, rho, F(1), 0, size),
              "sr_bound": bound(delta, gap, rho, F(1), sr, size)}
    assert values["bound"] <= min(values["rn_bound"], values["sr_bound"])
    return dict(expected, status="ok", rn=rn, other=other, normalized_fp32=fp32,
                n=n, sr_n=sr, **{key: str(value) for key, value in values.items()})


def determinant(matrix):
    total = F(0)
    for permutation in permutations(range(len(matrix))):
        term = F(1)
        for i, j in enumerate(permutation):
            term *= matrix[i][j]
        inversions = sum(permutation[i] > permutation[j] for i in range(len(matrix)) for j in range(i + 1, len(matrix)))
        total += (-1 if inversions % 2 else 1) * term
    return total


def expected_receiver(case):
    h, g, scale = (F(case[key]) for key in ("h", "g", "scale"))
    natives = [cell(int(word, 16), scale) for word in case["words"]]
    size, width = 1 << case["bits"], len(natives)
    gram = [[sum(F(row[i]) * F(row[j]) for row in case["W"]) for j in range(width)] for i in range(width)]
    assert all(gram[i][i] <= g <= h for i in range(width))
    for count in range(1, width + 1):
        for subset in combinations(range(width), count):
            minor = [[(h if i == j else 0) - gram[i][j] for j in subset] for i in subset]
            assert determinant(minor) >= 0, case["name"]
    candidate = [optimal_count(c[3], c[4], h, g, size) for c in natives]
    sr = [nearest_count(size * c[3] / c[4]) if c[4] else 0 for c in natives]
    expected = {"kind": "receiver", "name": case["name"], "candidate_counts": candidate}
    for name, counts in (("rn", [0] * width), ("sr", sr), ("candidate", candidate)):
        risk = F(0)
        for choices in product((0, 1), repeat=width):
            probability, errors = F(1), []
            for c, n, choice in zip(natives, counts, choices):
                probability *= F(n if choice else size - n, size)
                output = decode(c[2] if choice and c[2] is not None else c[1]) * scale
                errors.append(output - c[0])
            risk += probability * sum(sum(F(w) * e for w, e in zip(row, errors)) ** 2 for row in case["W"])
        certificate = sum(bound(c[3], c[4], h, g, n, size) for c, n in zip(natives, counts))
        assert risk <= certificate
        expected.update({name + "_loss": str(risk), name + "_bound": str(certificate),
                         name + "_admit": certificate <= F(case["budget"])})
    if "coordinated_codes" in case:
        errors = [decode(code) * scale - c[0] for code, c in zip(case["coordinated_codes"], natives)]
        expected["coordinated_loss"] = str(sum(sum(F(w) * e for w, e in zip(row, errors)) ** 2 for row in case["W"]))
        assert expected["coordinated_loss"] == case["coordinated_loss"]
    for key, value in case.get("expected", {}).items():
        assert expected[key] == value, (case["name"], key)
    return expected


def equal(actual, expected, location):
    assert actual == expected, "scientific field mismatch: " + location


def load_protocol(digest):
    raw = PROTOCOL.read_bytes()
    assert sha256(raw).hexdigest() == digest == PROTOCOL_SHA
    return json.loads(raw)


def verify(directory, digest):
    protocol = load_protocol(digest)
    specification = protocol["scalar_words"]
    first, last = map(lambda value: int(value, 16), specification["positive_inclusive_range"])
    positive = set(range(first, last + 1)) | {int(v, 16) for v in specification["extra_positive"]}
    words = sorted(positive | {value + 32768 for value in positive})
    counts = {"scalar_records": 0, "guards": 0, "strictly_below_both_bounds": 0}
    receivers = []
    with (directory / "cases.jsonl").open() as stream:
        rows = (json.loads(line) for line in stream)
        for word in words:
            for scale in map(F, protocol["scales"]):
                for ratio in map(F, protocol["ratios"]):
                    for bits in protocol["random_word_bits"]:
                        expected = expected_scalar(word, scale, ratio, bits)
                        equal(next(rows, None), expected, str((word, scale, ratio, bits)))
                        counts["scalar_records"] += 1
                        if expected["status"] == "guard":
                            counts["guards"] += 1
                        elif F(expected["bound"]) < min(F(expected["rn_bound"]), F(expected["sr_bound"])):
                            counts["strictly_below_both_bounds"] += 1
        for case in protocol["receiver_cases"]:
            expected = expected_receiver(case)
            equal(next(rows, None), expected, case["name"])
            receivers.append(expected)
        assert next(rows, None) is None
    report = json.loads((directory / "report.json").read_text())
    equal(report["results"], {"counts": counts, "receivers": receivers}, "report aggregates")
    assert report["protocol_sha256"] == digest
    assert report["source_commit"] == subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    for source in report["sources"]:
        assert sha256((ROOT / source["path"]).read_bytes()).hexdigest() == source["sha256"]
    return counts, receivers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    started = time.monotonic()
    counts, receivers = verify(args.directory, args.protocol_sha256)
    result = {"status": "complete", "candidate_imports": False, "counts": counts,
              "receivers": receivers, "wall_seconds": time.monotonic() - started,
              "peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    (args.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
