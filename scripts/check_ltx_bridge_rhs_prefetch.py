"""Price a cold RHS lookahead inside the connected LTX normalization bridge."""

import argparse
from functools import lru_cache, partial
import gzip
from hashlib import sha256
import json
from pathlib import Path

from ltx_bank_window_choice import source
from ltx_decoder_bank_transfer import RHS_PORT, VECTOR_LANES
from ltx_direct_ring_capture import CONTROL, PRIOR, TAP_DEPTH, direct_capture
from ltx_nonstallable_ingress import SOURCE_MODES, direct, ordinary, summarize
from ltx_nonstallable_source import overlap_plans
from ltx_spatial_pair_service import ARENA, BF16_BYTES, CHANNELS, DEPTH, K, N, RHS, STRIPES, WIDTH, div_up, k_groups, layer, source_schedule


REPORTS = CONTROL.parent.parent
INGRESS = REPORTS / "2026-12-20-ltx-nonstallable-ingress"


def factories(count, regime):
    yield from ((f"direct-{depth}", dict(direct_capture=partial(direct, depth=depth, period=1)))
                for depth in (TAP_DEPTH, DEPTH))
    patterns = {mode: source_schedule(mode, k_groups()) for mode in SOURCE_MODES}
    patterns["bank-window"] = source(144)
    for quota in (352, 431):
        plans = overlap_plans(quota, k_groups())
        patterns[f"deadline-read-{quota}"] = {**plans["first_k"], "write": list(range(STRIPES))}
    if regime == "continuous":
        for name, pattern in patterns.items():
            for space in (STRIPES * WIDTH // 3, STRIPES * WIDTH, count * STRIPES * WIDTH):
                factory = partial(ordinary, schedule=pattern, copy_budget=space, period=1)
                yield f"{name}-{space}", dict(direct_capture=factory)
    else:
        for name, pattern in patterns.items():
            yield name, dict(schedule=pattern)


def memoize(config):
    if "direct_capture" not in config:
        return config

    @lru_cache(maxsize=None)
    def capture(patches, groups, ticks, planes):
        return config["direct_capture"](patches, groups, ticks, planes)

    return dict(direct_capture=lambda p, groups, t, n: capture(p, tuple(map(tuple, groups)), t, n))


def comparison(calls, count, baseline, prices, rate, window, capacity, regime):
    rows = {}
    for mode, build in factories(count, regime):
        config = memoize(build)
        a = layer(calls[0], count, mode, True, *prices, argument_limit=capacity, rhs_rate=rate, **config)
        if a is None:
            continue
        profiles = {}
        for label, lead in window.items():
            b = layer(calls[1], count, mode, True, *prices, argument_limit=capacity,
                      rhs_rate=rate, prefill_ticks=lead, **config)
            assert b is not None
            row = dict(first=a["finish"] + baseline["bridge"],
                       final=a["finish"] + baseline["bridge"] + b["finish"] + baseline["join"],
                       argument_bytes=max(a["minimum_arg"], b["minimum_arg"]),
                       result_bytes=max(x["result_reserved"] for stage in (a, b) for x in stage["batches"]),
                       widths=[a["widths"], b["widths"]], starts=[a["batches"][0]["first_k_ready"],
                                                                  b["batches"][0]["first_k_ready"]])
            head = b["batches"][0]
            row["prefilled"] = head["schedules"][head["order"]].get("prefilled_rhs", 0)
            assert row["prefilled"] * div_up(RHS, rate) <= lead
            if "fifo_bytes" in head:
                row["ingress"] = summarize((a, b), baseline)["batches"]
            profiles[label] = row
        rows[mode] = profiles
    best = {k: min(((mode, v[k]) for mode, v in rows.items()),
                   key=lambda item: (item[1]["final"], item[1]["first"], item[1]["argument_bytes"], item[0]))
            for k in window}
    return dict(best=best, modes=rows)


def run(resolution, rate, *, source_floor=False, budget_witness=False):
    files = (CONTROL, PRIOR, INGRESS / f"result-{resolution}.json")
    parent, geometry = (json.loads(gzip.decompress(p.read_bytes())) for p in files[:2])
    held = json.loads(files[2].read_bytes())
    g = next(e for e in geometry["evidence"] if e["resolution"] == resolution)
    spatial = next(c for c in g["configurations"] if c["case"] == "spatial-sfc46")
    calls = spatial["calls"][1:3]
    assert calls[0]["layer"].endswith(".0.conv1.conv") and calls[1]["layer"].endswith(".0.conv2.conv")
    count = calls[0]["modes"][0]["patches"]
    assert count == calls[1]["modes"][0]["patches"]
    planes, rest = divmod(calls[0]["cold_rhs_bytes"], (CHANNELS // N) * len(k_groups()) * RHS)
    assert not rest
    residual_bytes = calls[0]["output_scalars"] * 2
    source_ticks = parent["transform_ticks"]
    if source_floor:
        source_ticks = div_up(parent["source_terms"] * K * BF16_BYTES, WIDTH)
    prices = (planes, source_ticks, parent["inverse_ticks"], residual_bytes)
    baseline = next(r for r in parent["rows"] if r["resolution"] == resolution and r["cold"] and r["mode"] == "tap-paused")
    vector_time = div_up(6 * calls[0]["output_scalars"], VECTOR_LANES)
    assert baseline["bridge"] == vector_time + div_up(2 * residual_bytes, WIDTH)
    # Both BF16 tensors (the skip and normalized output) coexist during
    # the bridge. RHS prefill uses only slots already budgeted in Conv2.
    assert 2 * residual_bytes <= ARENA
    window = {"disabled": 0, "shared": vector_time, "separate": baseline["bridge"]}
    results = {}
    variants = [("stallable", ARENA), ("continuous", ARENA)]
    if budget_witness:
        # The full-cap slow-weight replay's two-batch witness needs
        # this many bytes with the minimum two RHS credits.
        variants = [("continuous", cap) for cap in (1543039, 1543040)]
    elif not source_floor:
        variants.append(("continuous", 5 * ARENA // 8))
    for regime, cap in variants:
        result = comparison(calls, count, baseline, prices, rate, window, cap, regime)
        if not source_floor and rate == RHS_PORT and regime == "stallable":
            for native in (r for r in parent["rows"] if r["resolution"] == resolution and r["cold"]):
                archived = result["modes"][native["mode"]]["disabled"]
                assert archived["final"] == native["finish"]
                assert archived["first"] == native["first"]["finish"] + native["bridge"]
        if not source_floor and rate == RHS_PORT and regime == "continuous":
            for mode, previous in held["profiles"][f"1/{cap}"].items():
                actual = result["modes"].get(mode)
                assert (actual is None) == (previous is None)
                if previous:
                    for k in ("first", "final", "argument_bytes", "result_bytes", "widths"):
                        assert actual["disabled"][k] == previous[k], (mode, k)
        results[f"{regime}/{cap}"] = result
        print(resolution, rate, regime, cap, [(k, mode, row["final"], row["prefilled"])
              for k, (mode, row) in result["best"].items()], flush=True)
    return dict(resolution=resolution, rhs_rate=rate, windows=window, bridge_buffer_bytes=2 * residual_bytes,
                source_ticks=source_ticks, source_floor=source_floor,
                results=results, hashes={p.parent.name: sha256(p.read_bytes()).hexdigest() for p in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, choices=(128, 256), required=True)
    parser.add_argument("--rhs-rate", type=int, choices=(256, RHS_PORT), required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source-floor", action="store_true")
    mode.add_argument("--budget-witness", action="store_true")
    args = parser.parse_args()
    if args.budget_witness and (args.resolution, args.rhs_rate) != (256, 256):
        parser.error("--budget-witness is defined for resolution 256 and RHS rate 256")
    result = run(args.resolution, args.rhs_rate, source_floor=args.source_floor, budget_witness=args.budget_witness)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
