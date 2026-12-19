"""Join archived LTX errors and service calendars at identical receiver cuts."""

import argparse
from collections import Counter, defaultdict
from functools import reduce
import gzip
from hashlib import sha256
from itertools import groupby
import json
from math import ceil, prod
from pathlib import Path

from audit_ltx_streamed_inverse_service import BASE, PRECISION, TIMING, frozen
from ltx_banked_lowering_schedule import BANKS, MODES, PATCH, WORD_VALUES


CALENDAR = BASE / "2026-12-18-ltx-streamed-inverse-service"
BPS = (10000, 12500, 15000, 20000, 40000)
PROFILE = ("cap", "pitch", "matrix", "link", "receiver")


def eligible(region, route, denominator):
    scheme = route.partition("/")[0]
    return region["errors"][scheme]["norm2"] * denominator**2 <= region["reference"]["norm2"]


def join(record, regions):
    """Independently replay both archived histograms before using the join."""
    costs = {name: route["norm"] for name, route in record["best"].items()}
    ranks = {
        name: (route["norm"], route["rhs_loads"], name)
        for name, route in record["best"].items()
    }
    sets = [
        frozenset(name for name in costs if eligible(region, name, record["denominator"]))
        for region in regions
    ]
    assert Counter(route for choices in sets for route in choices) == record["eligibility"]
    winners = [min(choices, key=ranks.__getitem__) if choices else "none" for choices in sets]
    assert Counter(winners) == record["chosen"]
    return costs, sets


def benchmark(costs, sets, wait, fallback=None):
    """Compare fixed routes and an optimistic choice after complete ingress."""
    common = reduce(frozenset.intersection, sets)
    if fallback is None and not common:
        return None

    available = dict(costs)
    if fallback is not None:
        available["fallback"] = fallback
        common |= {"fallback"}
        sets = [choices | {"fallback"} for choices in sets]

    fixed = min(common, key=lambda route: (available[route], route))
    fixed_tick = available[fixed]
    # Give a fixed preferred route free eligibility and fallback. If no wide
    # fallback is available, this control reduces to the best universal route.
    flagged = min(
        sum(available[route] if route in choices else fallback for choices in sets)
        for route in (available if fallback is not None else common)
    )
    best = [min(available[route] for route in choices) for choices in sets]
    # The fallback is optimistically uncharged for waiting. Each narrow
    # schedule keeps its declared order and is translated if preparation starts late.
    delayed = sum(
        min(available[route] + wait.get(route, 0) for route in choices)
        for choices in sets
    )
    static = fixed_tick * len(sets)
    assert sum(best) <= flagged <= static
    return dict(
        static=fixed, static_ticks=static, flagged_static_ticks=flagged,
        oracle_ticks=sum(best), waited_ticks=delayed, selective_ticks=min(delayed, flagged),
        worst_oracle=max(best), worst_gain=fixed_tick - max(best),
        improved=sum(tick < fixed_tick for tick in best),
    )


def summarize(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    static = sum(row["static_ticks"] for row in values)
    oracle = sum(row["oracle_ticks"] for row in values)
    flagged = sum(row["flagged_static_ticks"] for row in values)
    selective = sum(row["selective_ticks"] for row in values)
    return dict(
        calls=len(values), static_ticks=static, oracle_ticks=oracle,
        delta_ticks=static - oracle, delta_flagged_ticks=flagged - oracle,
        flagged_ticks=flagged, selective_ticks=selective, delta_selective_ticks=flagged - selective,
        selective_calls=sum(row["flagged_static_ticks"] > row["selective_ticks"] for row in values),
        improved_regions=sum(row["improved"] for row in values),
        improved_calls=sum(row["static_ticks"] > row["oracle_ticks"] for row in values),
        improved_worst=sum(row["worst_gain"] > 0 for row in values),
    )


def run():
    calendar, calendar_sha = frozen(CALENDAR, "report.json.gz")
    precision, precision_sha = frozen(PRECISION, "schedule.json.gz")
    timing, timing_sha = frozen(TIMING, "report.json.gz")
    assert calendar["parents"] == dict(precision=precision_sha, timing=timing_sha)
    starts = {
        (row["operator"], row["mode"], row["prep_pitch"]): row["feed"]["first_prepare"]
        for row in timing["schedules"]
        if (row["layout"], row["ports"], row["write_gap"]) == ("aligned", "split", 1)
    }
    grouped = defaultdict(list)
    for row in precision["precision"]["records"]:
        if "norm2" in row["reference"]:
            grouped[row["operator"]].append(row)
    assert len(grouped) == 20 and sum(map(len, grouped.values())) == 105

    profiles = []
    records = sorted(
        (row for row in calendar["records"] if row["cut"] == "norm2"),
        key=lambda row: tuple(row[field] for field in PROFILE),
    )
    for profile, group in groupby(records, lambda row: tuple(row[field] for field in PROFILE)):
        comparisons = []
        operators = set()
        for row in group:
            assert row["operator"] not in operators and row["denominator"] == 128
            operators.add(row["operator"])
            regions = grouped[row["operator"]]
            assert len({region["region"] for region in regions}) == len(regions)
            costs, sets = join(row, regions)
            direct = costs["direct"]
            raw_ready = prod(PATCH) * ceil(row["channels"] / (BANKS * WORD_VALUES))
            wait = {
                name: max(0, raw_ready - starts[row["operator"], mode, pitch])
                for name in costs
                for mode, pitch in [(MODES[0], 1) if name == "direct" else (MODES[1], row["pitch"])]
            }
            comparisons.append(dict(
                operator=row["operator"], channels=row["channels"], panels=row["panels"], costs=costs,
                regions={region["region"]: sorted(choices) for region, choices in zip(regions, sets, strict=True)},
                raw_region_bytes=prod(PATCH) * row["channels"] * 2, wait=wait,
                uncovered=sum(not choices for choices in sets),
                native=benchmark(costs, sets, wait),
                **{f"fallback_{bp}": benchmark(costs, sets, wait, (direct * bp + 9999) // 10000) for bp in BPS},
            ))
        assert operators == set(grouped)
        profiles.append(dict(
            parameters=dict(zip(PROFILE, profile, strict=True)),
            totals={key: summarize(comparisons, key) for key in ("native", *(f"fallback_{bp}" for bp in BPS))},
            calls=comparisons,
        ))
    assert len(profiles) == 80
    return dict(status="complete", sha256=dict(precision=precision_sha, calendar=calendar_sha, timing=timing_sha,
                source=sha256(Path(__file__).read_bytes()).hexdigest()), profiles=profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(gzip.compress(json.dumps(result, separators=(",", ":")).encode(), mtime=0))
    for profile in result["profiles"]:
        if profile["parameters"] in [
            dict(cap=36864, pitch=1, matrix=1, link=4, receiver=receiver)
            for receiver in ("dedicated", "shared")
        ]:
            print(json.dumps({key: value for key, value in profile.items() if key != "calls"}))
    print("Verified", len(result["profiles"]) * 20, "joined rows against both archived histograms.")


if __name__ == "__main__":
    main()
