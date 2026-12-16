"""Independently verify the overlap cut ranks and finite witnesses."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

from winograd_overlap_cut import DIGEST, load_protocol


def residue_rank(rows, modulus):
    pivots = {}
    for row in rows:
        work = [entry % modulus for entry in row]
        for p, value in enumerate(work):
            if not value:
                continue
            known = pivots.get(p)
            if known is None:
                multiplier = pow(value, -1, modulus)
                pivots[p] = [entry * multiplier % modulus for entry in work[p:]]
                break
            work[p:] = [(a - value*b) % modulus for a, b in zip(work[p:], known, strict=True)]
    return len(pivots)


def dense_maps(shape, plane, model, axis):
    h, w = shape
    height, width = 2*h + 2, 2*w + 2
    coordinates = list(itertools.product(range(height), range(width)))
    filters = 1 if model == "separable-one" else 2

    def axis_suffix(component, d):
        if component == 1:
            return int(d in (1, 2))
        return int(d == 2) - int(d == 1)

    def term(channel, di, dj):
        if not (0 <= di < 3 and 0 <= dj < 3):
            return 0
        if filters == 1:
            return axis[di] * axis[dj]
        return int(di == 2*channel and dj == 2*channel)

    direct = [[term(c, a-i, b-j) for c in range(filters) for a, b in coordinates]
              for i, j in itertools.product(range(2*h), range(2*w))]
    suffix = [[axis_suffix(plane[0], a-2*i) * axis_suffix(plane[1], b-2*j)
               for _ in range(filters) for a, b in coordinates]
              for i, j in itertools.product(range(h), range(w))]
    return direct, suffix


def check_rank(record, protocol):
    h, w = record["shape"]
    direct, suffix = dense_maps(record["shape"], record["plane"], record["model"], protocol["axis"])
    expected = 4*h*w
    if record["model"] == "separable-one":
        expected -= max(h-2, 0) * max(w-2, 0)
    ranks = [4*h*w, h*w, expected+h*w]
    assert record["ranks"] == ranks and record["state_rank"] == expected
    assert [residue_rank(rows, 101) for rows in (direct, suffix, direct + suffix)] == ranks


def listed_inputs(h, w, size):
    height, width = 2*h, 2*w
    size_y = height * width
    counts = Counter({(0,)*p + (k,) + (0,)*(size_y-p-1): 1
                      for p in range(size_y) for k in range(1, size)})
    counts[tuple((size-1) * ((i+j) % 2) for i in range(height) for j in range(width))] += 1
    counts[(size-1,)*size_y] += 1
    if h == w == 1 and size == 2:
        counts.update(itertools.product((0, 1), repeat=4))
    return counts


def axis_map(u):
    p, q, r, s = u
    return p-r, q+r, r-q, q-s


def check_native(record, seen, size):
    h, w = record["shape"]
    width = 2*w
    height = 2*h
    values = tuple(record["input"])
    assert seen[values]

    def at(i, j):
        return values[i*width+j] if i < height and j < width else 0

    max_value = 0
    for y, x in itertools.product(range(0, height, 2), range(0, width, 2)):
        horizontal = [axis_map(tuple(at(y+i, x+j) for j in range(4))) for i in range(4)]
        for col in zip(*horizontal, strict=True):
            max_value = max(max_value, *map(abs, axis_map(col)))
    assert max_value == record["max_lhs"] and max_value <= 4*(size-1)
    assert record["last_plane_zero"] is True
    expected = [at(i, j) - at(i+2, j+2) for i in range(height) for j in range(width)]
    assert record["output"] == expected
    for i, j in itertools.product(range(height), range(width)):
        assert at(i, j) == sum(record["output"][(i+d)*width+j+d]
                              for d in range(0, min(height-i, width-j), 2))
    seen[values] -= 1


def rejected(call):
    try:
        call()
    except AssertionError:
        return
    raise AssertionError("corrupted evidence was accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol()
    ranks = json.loads((args.directory / "ranks.json").read_text())
    seen = {(tuple(shape), tuple(plane), model)
            for shape, plane, model in itertools.product(protocol["rank_shapes"], protocol["central_planes"], protocol["rank_models"])}
    for item in ranks:
        key = tuple(item["shape"]), tuple(item["plane"]), item["model"]
        assert key in seen
        seen.remove(key)
        check_rank(item, protocol)
    assert not seen
    target = next(item for item in ranks if item["shape"] == [3, 5] and item["model"] == "separable-one")
    rejected(lambda: check_rank(dict(target, state_rank=target["state_rank"]+1), protocol))

    native = {(tuple(shape), fmt): listed_inputs(*shape, size)
              for shape, (fmt, size) in itertools.product(protocol["native_shapes"], protocol["native_formats"].items())}
    first = None
    summary = Counter()
    with (args.directory / "native.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            key = tuple(record["shape"]), record["format"]
            check_native(record, native[key], protocol["native_formats"][key[1]])
            summary[record["format"]] += 1
            first = record if first is None else first
    assert all(not +value for value in native.values()) and first is not None
    fmt = first["format"]
    one = Counter({tuple(first["input"]): 1})
    rejected(lambda: check_native(dict(first, last_plane_zero=False), one, protocol["native_formats"][fmt]))
    wrong = [first["output"][0] + 1, *first["output"][1:]]
    rejected(lambda: check_native(dict(first, output=wrong), one, protocol["native_formats"][fmt]))
    rejected(lambda: check_native(first, Counter(), protocol["native_formats"][fmt]))
    audit = {"status": "complete", "protocol_sha256": DIGEST, "rank_cases": len(ranks),
             "native_cases": dict(summary), "corruptions_rejected": protocol["controls"]}
    (args.directory / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
