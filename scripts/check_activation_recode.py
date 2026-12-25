"""Exact finite A4 recoding controls for the same W8 projections."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from check_activation_beats import (
    STRATUM, archived, dot, nearest, policies, project, scale_pair, summarize,
)


MINIMUM = 1 << 23
MAXIMUM = 255 << 269
LIMIT = 7


def previous(s):
    """Previous positive normal BF16 scale in units of 2^-149."""
    if s == MINIMUM:
        return 0
    return s - (1 << (s.bit_length() - 8 - int(s.bit_count() == 1)))


def transitions(x):
    """As scale increases a magnitude falls from d+1 to d at these scales."""
    events = defaultdict(list)
    for i, v in enumerate(x):
        if not v:
            continue
        for d in range(LIMIT):
            up, after = scale_pair(2 * abs(v), 2 * d + 1, 7)
            # If d is odd the exact tie rounds up in magnitude.
            strict = d % 2 and up * (2 * d + 1) == 2 * abs(v)
            events[after if strict else up].append((i, -1 if v > 0 else 1))
    return events


def optimal(n, d, lo, hi):
    """Minimize d*s^2 - 2*n*s on the closed interval of normal BF16 scales."""
    if n <= lo * d:
        return lo
    if n >= hi * d:
        return hi
    top, _ = scale_pair(n, d, 7)
    bottom = previous(top)
    return bottom if 2 * n <= (bottom + top) * d else top


def loss(moment, scale):
    y2, xy, x2 = moment
    return y2 + scale * (scale * x2 - 2 * xy)


def at_scale(matrix, x, s):
    c = [max(-LIMIT, min(LIMIT, nearest(v, s))) for v in x]
    error = [v - s * q for v, q in zip(x, c, strict=True)]
    residual = project(matrix, error)
    return dot(error, error), dot(residual, residual)


def sweep(matrix, x, y):
    """Each point belongs to one interval. The in-range envelope forbids overload."""
    events = transitions(x)
    columns = list(zip(*matrix, strict=True))
    c = [LIMIT * ((v > 0) - (v < 0)) for v in x]
    w = project(matrix, c)
    xx, yy = dot(x, x), dot(y, y)
    cover, _ = scale_pair(max(map(abs, x)), LIMIT, 7)
    choices = {}
    lo = MINIMUM

    def consider(key, moment, start, end):
        s = optimal(moment[1], moment[2], start, end)
        record = loss(moment, s), s
        if key not in choices or record < choices[key]:
            choices[key] = record

    for boundary in sorted(events) + [None]:
        hi = previous(boundary) if boundary is not None else MAXIMUM
        if lo <= hi:
            src = xx, dot(c, x), dot(c, c)
            dst = yy, dot(w, y), dot(w, w)
            consider("source", src, lo, hi)
            consider("output", dst, lo, hi)
            if hi >= cover:
                consider("output_covering", dst, max(lo, cover), hi)
        if boundary is None:
            break
        for i, delta in events[boundary]:
            c[i] += delta
            col = columns[i]
            w = [v + delta * b for v, b in zip(w, col, strict=True)]
        lo = boundary
    assert not any(c) and not any(w)
    result = {}
    for key, (objective, s) in choices.items():
        assert MINIMUM <= s <= MAXIMUM and s % (1 << (s.bit_length() - 8)) == 0
        se, de = at_scale(matrix, x, s)
        assert objective == (se if key == "source" else de)
        result[key] = de

    peak = max(map(abs, x))
    probes = [scale_pair(peak * level, 16 * LIMIT, 7)[0] for level in (12, 14, 15, 16)]
    candidates = [(at_scale(matrix, x, s), s) for s in probes]
    pair, _ = min(candidates, key=lambda item: (item[0][0], item[1]))
    assert pair[0] >= choices["source"][0]
    result["four_source"] = pair[1]
    result["four_output"] = min(cost[1] for cost, _ in candidates)
    assert all(v >= result["output"] for v in result.values())
    return result, choices, len(events)


def audit_small():
    """Exhaust an independent tie-rich signed instance over 32,512 scales."""
    x = [v * (1 << 140) for v in (1, -3, 5, 7, -9, 0, 13)]
    matrix = [[0, 2, 1, -1, 1, 2, 3], [3, -1, 1, 1, 0, -2, 1]]
    y = project(matrix, x)
    _, choices, _ = sweep(matrix, x, y)
    brute = defaultdict(list)
    for exp in range(16, 270):
        for mantissa in range(128, 256):
            s = mantissa << exp
            se, de = at_scale(matrix, x, s)
            brute["source"].append((se, s))
            brute["output"].append((de, s))
            if s * LIMIT >= max(map(abs, x)):
                brute["output_covering"].append((de, s))
    assert {k: min(pairs) for k, pairs in brute.items()} == choices


def check_block(block):
    positions = sorted(STRATUM)
    matrix, inputs, _, hashes = archived(block, positions)
    diagonal = [dot(col, col) for col in zip(*matrix, strict=True)]
    rows, certificates = [], []
    for position, x in zip(positions, inputs, strict=True):
        y = project(matrix, x)
        costs = policies(matrix, diagonal, x, y, LIMIT)
        controls, choices, events = sweep(matrix, x, y)
        assert controls["output_covering"] <= costs["cover"]
        assert controls["four_output"] <= costs["cover"]
        costs.update(controls)
        rows.append((dot(y, y), costs))
        certificates.append(dict(
            position=position, boundaries=events,
            scale_units={k: hex(s) for k, (_, s) in choices.items()},
            ratio={k: float(v / costs["cover"]) for k, v in costs.items()},
        ))
    stats = summarize(rows)
    for name in ("output", "output_covering", "four_source", "source", "four_output"):
        stats["policies"][name].update(
            loses_to_split8=sum(c["split8"] < c[name] for _, c in rows),
            beats_split8=sum(c["split8"] > c[name] for _, c in rows),
        )
    return dict(block=block, hashes=hashes, grid=stats, positions=certificates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit_small()
    output = [check_block(block) for block in (0, 1, 2)]
    args.output.write_text(json.dumps(output, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
