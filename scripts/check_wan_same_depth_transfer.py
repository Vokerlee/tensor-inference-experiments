"""Compare two archived clips at one Wan site with identical early metadata."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from check_wan_cache_phase_formats import CONTRACTS, exact_metrics, passes, prices
from compare_wan_observer_value import decision
from learned_wan_receiver_admission import PROTOCOL, ROOT, packets, receive, wan_sources, wan_weights


LAYER = 14
PAIR = 0
POSITION = 0
CALLS = (60, 94)
PRIOR = (
    "reports/statistics/2026-12-20-wan-cache-phase-formats/result.json.gz"
)
BEAR = (
    "reports/statistics/2026-12-01-wan-temporal-controls/"
    "wan-real-video-capture-20261201"
)
MATCH_FIELDS = (
    "layer", "input_shape", "cache_shape", "output_shape", "padded_shape",
    "kernel", "stride", "dilation", "groups", "native_pairs", "sample_shape",
)


def checked_bytes(path, digest):
    data = (ROOT / path).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Digest mismatch: {path}")
    return data


def capture(directory):
    return json.loads(gzip.decompress((ROOT / directory / "report.json.gz").read_bytes()))


def compare_inputs(case_pair, calendars, contract, divisor):
    static = calendars["static"]
    paid = calendars["early_hint"]
    common = decision(static, lambda mask: all(passes(case, mask, contract, divisor)
                                                for case in case_pair))
    oracle = [decision(paid, lambda mask: passes(case, mask, contract, divisor))
              for case in case_pair]
    target = max(plan["finish"] for plan in oracle)
    support = [
        sorted(mask for mask, plan in static.items()
               if plan["allowed"] and plan["finish"] <= target
               and passes(case, mask, contract, divisor))
        for case in case_pair
    ]
    return dict(contract=contract, divisor=divisor, target=target,
                fixed=common, paid_oracle=oracle, raw=static[""]["finish"],
                per_input_static_support=support,
                common_static_support=sorted(set(support[0]).intersection(support[1])))


def run():
    protocol = json.loads(PROTOCOL.read_bytes())
    prior = gzip.decompress((ROOT / PRIOR).read_bytes())
    original = json.loads(prior)[f"wan-{LAYER}"]
    weights_path = f'{protocol["weights"]}/layer{LAYER:03d}-weights.npz'
    weight_hash = protocol["files"][weights_path]
    kernels, unit = wan_weights(checked_bytes(weights_path, weight_hash), protocol["outputs"])
    floor = 1 << (protocol["amplitude_floor_power"] - unit)
    directories = (protocol["capture"], BEAR)
    captures = [capture(directory) for directory in directories]
    if captures[0]["checkpoint"] != captures[1]["checkpoint"]:
        raise ValueError("The clips use different checkpoints")
    frame_hashes = [item["input"]["frames_sha256"] for item in captures]
    if len(set(frame_hashes)) != 2:
        raise ValueError("The clips are not independent inputs")

    menu = original["menu"]
    calendars = prices(menu)
    results = []
    for call in CALLS:
        metas = [item["calls"][call] for item in captures]
        if any(metas[0][field] != metas[1][field] for field in MATCH_FIELDS):
            raise ValueError(f"Different early geometry for call {call}")
        array_hashes = [item["arrays_sha256"] for item in metas]
        if len(set(array_hashes)) != 2:
            raise ValueError(f"Identical captured arrays for call {call}")
        cases = []
        for directory, meta in zip(directories, metas, strict=True):
            raw = checked_bytes(f'{directory}/{meta["arrays"]}', meta["arrays_sha256"])
            pair, position, source = next(wan_sources(raw, [POSITION]))
            if (pair, position) != (PAIR, POSITION):
                raise ValueError(f"Another sampled site in call {call}")
            rows = packets(source, kernels, {}, ())
            left = receive(rows[0], (), unit)
            quality = {mask: exact_metrics(rows, mask, unit, floor, left) for mask in menu}
            cases.append(dict(quality=quality))
        expected = next(case["quality"] for case in original["cases"]
                        if (case["call"], case["temporal_pair"], case["position"])
                        == (call, PAIR, POSITION))
        if cases[0]["quality"] != expected:
            raise ValueError(f"Original replay changed for call {call}")
        comparisons = [compare_inputs(cases, calendars, name, divisor)
                       for name, divisor in CONTRACTS]
        results.append(dict(call=call, layer=LAYER, temporal_pair=PAIR, position=POSITION,
                            cache_depth=metas[0]["cache_shape"][2],
                            address_input_sha256=array_hashes, comparisons=comparisons))
    return dict(captures=directories, frame_sha256=frame_hashes, weight_sha256=weight_hash,
                prior_case_sha256=sha256(prior).hexdigest(), menu_size=len(menu),
                verified_original_cases=len(CALLS), results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")


if __name__ == "__main__":
    main()
