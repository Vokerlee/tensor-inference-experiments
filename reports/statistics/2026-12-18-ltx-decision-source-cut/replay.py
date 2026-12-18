"""Match archived LTX quality with source retention before choosing a lowering."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from audit_ltx_source_state import (
    best_capacity, frozen_calendar, peak_for_times, prefix_profile,
)
from ltx_banked_lowering_schedule import BANKS, LHS_BYTES, MODES, PATCH, RESULT_BYTES, WORD_BYTES, WORD_VALUES

ROOT = Path(__file__).resolve().parents[1]
BANKED = ("ltx-banked-lowering-schedule", "0c48ca889d7622bd0485daff55457711ab961d36e6de271cb7d4f6efdfd4f22d")
SOURCE = ("ltx-source-state", "109013e594d68b19367e6fb76bdb1eb8af6a480faff4501c153853806f121478")
ORDERS = ("panel-major", "tile-major")
CAPS = (84 << 10, 96 << 10, 112 << 10, 256 << 10, 512 << 10, 1024 << 10)


def read_archive(name, digest):
    path = ROOT / f"2026-12-17-{name}" / "evidence.zip"
    assert sha256(path.read_bytes()).hexdigest() == digest
    with ZipFile(path) as capsule:
        return json.loads(gzip.decompress(capsule.read("report.json.gz")))


def delayed_capacity(inputs, begin, release):
    packets, reads, first, final, latency = inputs
    shift = max(0, release - begin)
    profile = (packets, {word: release for word in reads},
               tuple(value + shift for value in first),
               tuple(value + shift for value in final), latency)
    scores, events, _ = prefix_profile(*profile, WORD_BYTES, LHS_BYTES)
    launch = tuple(range(begin + shift, begin + shift + len(packets)))
    upper = peak_for_times(scores, events, launch)
    _, exact = best_capacity(scores, events, upper)
    return shift, max(exact, len(reads) * WORD_BYTES)


def menus(shapes, archived):
    output = {}
    for shape, item in shapes.items():
        channels, panels = map(int, shape.split("/"))
        chunks = channels // WORD_VALUES
        release = PATCH[0] * PATCH[1] * PATCH[2] * ((chunks + BANKS - 1) // BANKS)
        operator = item["operators"][0]
        norm_ticks = 8 * (12 * panels + 4)
        routes = []
        for mode, order in product(MODES, ORDERS):
            prior = item["profiles"][f"{mode}/{order}"]
            row = archived[operator, mode]
            series = row["credit_series"][f"{order}/1/4/local"][str(RESULT_BYTES)]
            assert series["last_spatial_group"] == prior["frozen_end"]
            assert series["result_peak"] + 32 * panels * 512 <= RESULT_BYTES
            inputs, begin, _ = frozen_calendar(channels, panels, mode, order, row)
            shift, exact = delayed_capacity(inputs, begin, release)
            assert exact >= prior["exact"]
            routes.append(dict(mode=mode, order=order, early=prior["exact"], late=exact,
                               ticks=prior["frozen_end"] + norm_ticks, wait=shift,
                               raw=prior["raw_read_bytes"], input_release=release))
        output[shape] = routes
    return output


def costs(routes, cap, eligible, fallback, delayed=False):
    key = "late" if delayed else "early"
    return tuple(min((route["ticks"] + (route["wait"] if delayed else 0)
                      for route in routes
                      if route["mode"] == mode and route[key] <= cap and mode in eligible),
                     default=fallback)
                 for mode in MODES)


def policies(regions):
    by_operator = defaultdict(lambda: [0, 0])
    by_shape = defaultdict(lambda: [0, 0])
    waited_by_operator = Counter()
    pure = waited = 0
    counted = Counter()
    for shape, operator, instant, deferred, fallback in regions:
        pure += min(*instant, fallback)
        waited += min(*deferred, fallback)
        waited_by_operator[operator] += min(*deferred, fallback)
        for group in (by_operator[operator], by_shape[shape]):
            for index, value in enumerate(instant):
                group[index] += min(value, fallback)
        counted["no_encoded_route_faster_than_fallback"] += min(instant) >= fallback
        counted["late_no_encoded_route_faster_than_fallback"] += min(deferred) >= fallback
    fixed_operator = sum(min(pair) for pair in by_operator.values())
    fixed_shape = sum(min(pair) for pair in by_shape.values())
    hybrid = sum(min(*pair, waited_by_operator[operator]) for operator, pair in by_operator.items())
    wait_candidates = sorted(operator for operator, pair in by_operator.items()
                             if waited_by_operator[operator] < min(pair))
    assert pure <= fixed_operator <= fixed_shape and pure <= waited
    assert pure <= hybrid <= min(waited, fixed_operator)
    return dict(pure=pure, waited=waited, fixed_operator=fixed_operator,
                fixed_shape=fixed_shape, hybrid=hybrid, wait_candidates=wait_candidates, **counted)


def controls():
    raw = (("a",), ("b",))
    shift, exact = delayed_capacity((raw, {"a": 0, "b": 1}, (2, 3), (3, 4), 1), 1, 2)
    assert shift == 1 and exact >= 2 * WORD_BYTES
    rows = (("a", 0, (10, 8), (14, 11), 20), ("a", 0, (10, 20), (14, 20), 20))
    out = policies(rows)
    assert (out["pure"], out["fixed_operator"], out["waited"]) == (18, 20, 25)
    selective = (("a", 0, (10, 8), (10, 9), 20), ("a", 0, (10, 20), (10, 20), 20),
                 ("a", 1, (10, 20), (14, 20), 20))
    out = policies(selective)
    assert (out["hybrid"], out["fixed_operator"], out["waited"]) == (29, 30, 33)
    assert out["wait_candidates"] == [0]


def study():
    controls()
    parent = read_archive(*BANKED)
    shapes = read_archive(*SOURCE)["records"]
    operator_shapes = {operator: shape for shape, row in shapes.items() for operator in row["operators"]}
    archived = {(row["operator"], row["mode"]): row for row in parent["schedules"]
                if (row["layout"], row["ports"], row["write_gap"], row["prep_pitch"]) == ("aligned", "split", 1, 1)}
    variants = menus(shapes, archived)
    observed = parent["norm_quality"]
    assert len(observed) == 105 and len({row["operator"] for row in observed}) == 20
    results = {}
    detail = {}
    for cap, divisor, factor in product(CAPS, (64, 128), (1, 2, 4)):
        rows = []
        for row in observed:
            operator = row["operator"]
            shape = operator_shapes[operator]
            menu = variants[shape]
            eligible = frozenset(mode for mode, value in row["modes"].items()
                                 if value["sse"] * divisor**2 <= value["reference_energy"])
            assert MODES[1] not in eligible or MODES[0] in eligible
            timing = {mode: min(entry["ticks"] for entry in menu if entry["mode"] == mode) for mode in MODES}
            fallback = factor * max(timing.values())
            rows.append((shape, operator, costs(menu, cap, eligible, fallback),
                         costs(menu, cap, eligible, fallback, delayed=True), fallback))
        key = f"{cap}/{divisor}/{factor}"
        results[key] = policies(rows)
        detail[key] = rows
    print("TOTALS", json.dumps(results, sort_keys=True), flush=True)
    return dict(variants=variants, totals=results, regions=detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.dumps(study(), separators=(",", ":"), sort_keys=True).encode()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_bytes(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    main()
