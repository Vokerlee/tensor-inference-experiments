"""Audit exact digit schedules and price complete temporal pairs from LTX metadata."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random

from narrow_filtering import direct, execute, grid


ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / "reports/statistics/2026-12-02-ltx-native-convolution-captures"
HASHES = {
    128: "537a4d6a17d709255f40ec8d2eace3caba70c9a5efd2565d9fcb503cec9e17bb",
    256: "494ee1b5168c392394d2fd113e03df43d55f94929c4b1170ccace5d118b80bdb",
}
# x storage, w storage, issues, prepared weight panels, input adds and inverse adds
# Costs are per 2x2x2 tile and one physical reduction and output group.
MODES = {
    "narrow": (1, 1, 184, 176, 248, 232),
    "wide_weights": (1, 2, 128, 64, 192, 176),
    "wide_inputs": (2, 1, 120, 120, 192, 168),
    "wide_both": (2, 2, 64, 64, 192, 112),
}


def ceil(n, k):
    return (n + k - 1) // k


def check_numeric():
    rng = random.Random(24122026)
    rows = []
    for dim, wide_x, wide_w in product((1, 2, 3), (False, True), (False, True)):
        length = 128 if wide_x else 256
        count = (1 + int(not wide_x)) * 4 ** dim + int(not wide_w) * (4 ** dim - 2 ** dim)
        calls = peak = intermediate = 0
        for draw in (lambda: 127, lambda: -127, lambda: rng.choice((-127, 127)),
                     lambda: rng.randint(-127, 127)):
            x = [{p: draw() for p in grid(4, dim)} for _ in range(length)]
            w = [{p: draw() for p in grid(3, dim)} for _ in range(length)]
            result, issued, raw, accumulation = execute(x, w, dim, wide_x, wide_w)
            assert result == direct(x, w, dim)
            assert issued == count
            calls += 1
            peak = max(peak, raw)
            intermediate = max(intermediate, accumulation)
        rows.append(dict(dim=dim, wide_x=wide_x, wide_w=wide_w,
                         channels=length, calls=calls, issues=count,
                         max_raw=peak, max_inverse=intermediate))
    return rows


def direct_schedule(t, h, w, c):
    """Count complete K panels after omitting identically padded packets."""
    masks = Counter()
    for y, x in product(range(h), range(w)):
        valid = tuple(i for i, (_, dy, dx) in enumerate(grid(3, 3))
                      if 0 <= y + dy - 1 < h and 0 <= x + dx - 1 < w)
        masks[valid] += t
    # Channel-major within a tap, contiguous taps in tensor order.
    schedules = []
    for stride in sorted({c, 256 * ceil(c, 256)}):
        packets = 0
        for mask, repeats in masks.items():
            present = set()
            for tap in mask:
                start = tap * stride
                present.update(range(start // 256, ceil(start + c, 256)))
            packets += repeats * len(present)
        schedules.append((packets, ceil(26 * stride + c, 256)))
    return sorted(set(schedules))


def geometry(call, price):
    _, c, frames, h, w = call["input_shape"]
    batch, n, t, height, width = call["output_shape"]
    assert call["kernel"] == [3, 3, 3] and call["stride"] == call["dilation"] == [1, 1, 1]
    assert call["module_padding"] == [0, 1, 1] and call["padding_mode"] == "zeros"
    assert batch == call["groups"] == 1 and (frames, h, w) == (t + 2, height, width)
    if t < 2:
        return None
    assert h % 2 == w % 2 == 0
    full = t - t % 2
    tiles, outputs = full * h * w // 8, ceil(n, 128)
    direct_cost, d_calls, d_panels = min((m + price * l, m, l)
                                         for m, l in direct_schedule(full, h, w, c))
    data = {"direct": [direct_cost, d_calls, d_panels, direct_cost]}
    for mode, (bx, bw, issues, panels, adds, receive) in MODES.items():
        groups = ceil(c, 256 // bx)
        matrix = groups * tiles * issues
        weight_bytes = groups * panels * (256 // bx) * 128 * bw
        rhs = weight_bytes // 32768
        assert weight_bytes % 32768 == 0
        serial = matrix + rhs * price
        vector = groups * tiles * max(adds, receive)
        data[mode] = [serial, matrix, rhs, max(serial, vector)]
    return dict(shape=[c, n, t, h, w], tiles=tiles, outputs=outputs, data=data)


def summarize(calls, price):
    by_shape = Counter()
    ceilings = Counter()
    eligible = 0
    direct_total = 0
    best_total = 0
    for call in calls:
        result = geometry(call, price)
        if result is None:
            continue
        eligible += 1
        data = result["data"]
        direct_cost = data["direct"][0]
        direct_total += result["outputs"] * direct_cost
        best_total += result["outputs"] * min(value[0] for value in data.values())
        for mode, values in data.items():
            ceilings[mode + "_wins"] += values[0] < direct_cost
            ceilings[mode + "_vector_survives"] += values[3] < direct_cost
        by_shape[tuple(result["shape"])] += 1
    examples = []
    for shape, count in sorted(by_shape.items()):
        match = next(call for call in calls
                     if [call["input_shape"][1], call["output_shape"][1],
                         *call["output_shape"][2:]] == list(shape))
        examples.append(dict(calls=count, **geometry(match, price)))
    return dict(eligible=eligible, price=price, direct=direct_total, best=best_total,
                comparisons=dict(ceilings), cases=examples)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    result = dict(arithmetic=check_numeric(), shapes={})
    for side, expected in HASHES.items():
        path = CAPTURES / f"ltx-bitchecked-native{side}-20261202" / "report.json.gz"
        assert sha256(path.read_bytes()).hexdigest() == expected
        doc = json.loads(gzip.decompress(path.read_bytes()))
        calls = doc["calls"]
        assert len(calls) == 45 and doc["status"] == "complete"
        result["shapes"][side] = [summarize(calls, p) for p in (0, 128)]
        for row in result["shapes"][side]:
            print(side, row["price"], row["eligible"], row["comparisons"])
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
