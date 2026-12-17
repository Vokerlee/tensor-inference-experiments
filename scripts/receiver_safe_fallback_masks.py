"""Combine timed fallback choices with signed two-input receiver cuts."""

import gzip
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from exact_operand_gap import Gap, Service
from fallback_substitution import contained, families
from learned_exact_operand_gap import source as packed_source
from paired_convolution_lowering import INPUT, KERNEL_X2, OUTPUT, flatten, round_grid, two_axes
from paired_prefix_bound import pair_energy, prefix_dyadic, scaled, subtract
from parametric_receiver_admission import budget_coefficients, covered


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-17-paired-prefix-bound"


def archive():
    manifest = json.loads((PARENT / "index.json").read_bytes())
    raw = (PARENT / "evidence.zip").read_bytes()
    identity = sha256(raw).hexdigest()
    item, = [item for item in manifest["files"] if item["archive"] == "evidence.zip"]
    assert item["sha256"] == identity and item["bytes"] == len(raw)
    with ZipFile(BytesIO(raw)) as capsule:
        return json.loads(gzip.decompress(capsule.read("report.json.gz"))), identity


def times(sizes, lead, backing, raw):
    return tuple(Gap(i, len(sizes) + lead + i, value, len(sizes) + lead + i if backing else None, raw)
                 for i, value in enumerate(sizes))


def masked(energy, flags):
    left, right = flags
    high, cross, low = energy
    return (high if right else 0, cross if left and right else 0, low if left else 0)


def total(terms):
    return tuple(sum(values) for values in zip(*terms, strict=True))


def point_value(terms, coefficient):
    a, b, c = terms
    return 0, 0, (a * coefficient + b) * coefficient + c


def numerical(groups, flags, sector, divisor):
    """Check a common tolerance after concatenating two separate pair outputs."""
    bits = tuple(flags[start:start + 2] for start in range(0, len(flags), 2))
    reference = total([item["reference"] for item in groups])
    exact = total([masked(item["exact"], mask) for item, mask in zip(groups, bits, strict=True)])
    error = total([masked(item["bound"], mask) for item, mask in zip(groups, bits, strict=True)])
    low, high = sector
    allowed = covered((budget_coefficients(reference, exact, divisor),), low, high)
    if not any(flags):
        return True, True
    if "anchor" in groups[0]:
        anchor = total([item["anchor"] for item in groups])
        tail = total([item["tail"] for item in groups])
        if low == high:
            # At a fixed receiver coefficient the three norms are constant.
            anchor, tail, error = (point_value(terms, low) for terms in (anchor, tail, error))
            low, high = 0, 1
        safe = prefix_dyadic(anchor, tail, error, divisor, low, high,
                            inverse_theta=4, payload_bits=30)
    else:
        safe = covered((budget_coefficients(reference, error, divisor),), low, high)
    assert not safe or allowed
    return allowed, safe


def compare_numerical(groups, domain, settings):
    results = []
    envelope = domain["max_envelope"]
    for sector, divisor in settings:
        rows = []
        for mask in domain["masks"]:
            exact, certified = numerical(groups, mask["mask"], sector, divisor)
            rows.append(dict(mask=mask["mask"], exact=exact, certified=certified))
        winners = {}
        for label in ("exact", "certified"):
            allowed = [mask for mask, a in zip(domain["masks"], rows, strict=True) if a[label]]
            selections = {
                "numerical": allowed,
                "timed": [row for row in allowed if row["joint"] is not None],
                "substitution": [row for row in allowed if row["fallback"] is not None],
                "single_envelope": [row for row in allowed if envelope and contained(row["mask"], envelope["mask"])],
            }
            winners[label] = {key: max((sum(row["mask"]) for row in options), default=None)
                              for key, options in selections.items()}
            values = list(winners[label].values())
            assert values[0] is not None
            assert all(a is not None and a >= b for a, b in zip(values, values[1:]) if b is not None)
        assert all(winners["certified"][key] is None or winners["certified"][key] <= value
                   for key, value in winners["exact"].items())
        allows = {tuple(row["mask"]) for row in rows if row["exact"]}
        missing = next(([list(low), list(high)] for high in sorted(allows)
                        for low in (tuple(row["mask"]) for row in rows)
                        if contained(low, high) and low not in allows), None)
        results.append(dict(sector=sector, divisor=divisor, outcomes=rows, maxima=winners, nonhereditary=missing))
    return results


def gemm_sources(captured):
    prefix = next(row for row in captured["cases"] if row["prefix"] == 2)
    pairs = [row for row in prefix["pairs"] if row["pairing"] == "adjacent"]
    assert len(pairs) == 24
    for start in range(0, len(pairs), 2):
        chunk = pairs[start:start + 2]
        indices = tuple(row[side] for row in chunk for side in ("left", "right"))
        records = [row["energy"] for row in chunk]
        yield indices, [dict(reference=row["reference"], exact=row["exact_error"], bound=row["tight_error_bound"],
                             anchor=row["anchor"], tail=row["tight_tail_bound"]) for row in records]


def gemm(captured, sizes):
    records = []
    for (indices, groups), lead, reveal, reduction in product(
            gemm_sources(captured), (0, 3), (1, 4), (64, 128)):
        gaps = times([sizes[index] for index in indices], lead, True, 512)
        capacity = 2048 - reduction
        domain = families(gaps, 260, reveal, capacity, Service())
        results = compare_numerical(groups, domain, product(((-1, 0), (0, 1), (-1, -1)), (32, 64, 128)))
        records.append(dict(rows=indices, lead=lead, reveal=reveal, capacity=capacity,
                            domain=domain, results=results))
    return records


def compact_integer_packet(values, step):
    assert len(values) == 16 and all(abs(value) < 128 for value in values)
    codes = tuple(round(v / step) for v in values)
    residual = tuple(value - code * step for value, code in zip(values, codes, strict=True))
    assert all(-128 <= q <= 127 for q in codes) and all(-2 <= value <= 2 for value in residual)
    bits = sum((value + 2) << (3 * i) for i, value in enumerate(residual))
    extension = bits.to_bytes(6, "little")
    stored = int.from_bytes(extension, "little")
    assert tuple(q * step + (stored >> (3 * i) & 7) - 2 for i, q in enumerate(codes)) == values
    return 4 + len(codes) + len(extension)


def conv_input(row, mode):
    if mode == "direct":
        sizes = tuple(compact_integer_packet(flatten(patch), row["step"]) for patch in row["patches"])
        return sizes, dict(reference=row["reference"], exact=row["early"], bound=row["residual_bound"])

    assert mode == "spatial-f2"
    source = [two_axes(INPUT, patch) for patch in row["patches"]]
    sizes = tuple(compact_integer_packet(flatten(patch), row["step"]) for patch in source)
    errors = [subtract(flatten(round_grid(patch, row["step"])), flatten(patch)) for patch in source]
    weights = two_axes(KERNEL_X2, row["kernel"])
    cap = sum((OUTPUT[y][i] * OUTPUT[x][j] * weights[i][j])**2
              for x, y, i, j in product(range(2), range(2), range(4), range(4)))
    bound = scaled(pair_energy(*errors), cap)
    a, b, c = subtract(bound, row["transformed_cast"])
    assert a >= 0 and c >= 0 and b * b <= 4 * a * c
    return sizes, dict(reference=row["reference"], exact=row["transformed_cast"], bound=bound)


def convolution(captured):
    records = []
    for start, lead, reveal, reduction in product(range(0, 16, 2), (0, 2), (1, 4), (8, 16)):
        routes = {}
        widths = None
        for mode in ("direct", "spatial-f2"):
            pairs = [conv_input(row, mode) for row in captured[start:start + 2]]
            mode_widths = tuple(width for sizes, _ in pairs for width in sizes)
            if widths is None:
                widths = mode_widths
                gaps = times(widths, lead, True, 32)
                domain = families(gaps, 20, reveal, 128 - reduction, Service(scratch=64))
            else:
                assert widths == mode_widths
            result = compare_numerical([item for _, item in pairs], domain,
                                       product(((-1, 0), (0, 1), (-1, -1)), (1, 2, 4)))
            routes[mode] = dict(domain=domain, results=result)
        records.append(dict(pairs=[start, start + 1], lead=lead, reveal=reveal, capacity=128 - reduction, routes=routes))
    return records


def study():
    modal, data_id = archive()
    packed, packed_id = packed_source()
    sizes = {row["row"]: row["int8_total"] for row in packed["int4"]["rows"]}
    assert len(sizes) == 48
    result = dict(pair_data=data_id, packed_data=packed_id, gemm=gemm(modal["gemm"], sizes),
                  convolution=convolution(modal["lowering"]["rows"]))
    assert len(result["gemm"]) == 96 and len(result["convolution"]) == 64
    return result
