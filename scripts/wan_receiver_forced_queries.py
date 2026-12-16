"""Transfer the exact-lane information bound to matched Wan temporal convolution."""

import argparse
import gzip
import json
from pathlib import Path

from learned_wan_receiver_admission import (
    PROTOCOL, Interval, bound_receiver, files, joined, packets, receive, true_cut,
    wan_sources, wan_weights, weight_descriptors,
)
from shared_shift_selective_refinement import fail, optimal_exact
from source_reuse_observer import read_archive


ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "reports/statistics/2026-12-17-directional-wan-observer/evidence.zip"
GROUP = 32
CUTS = ("local", "sum", "difference")
DIVISORS = (32, 64, 128, 256, 512)


def first_boxes(raw, reference, finite, unit):
    baseline = bound_receiver(raw, (), GROUP, "dyadic", unit)
    boxes = []
    for (x, error), ref, got in zip(baseline, reference, finite, strict=True):
        limited = Interval(max(x.lo, got - error.hi), min(x.hi, got - error.lo))
        assert limited.contains(ref)
        boxes.append((limited, error))
    return boxes


def cut_records(left, right, refs, measured, floor, recorded, cut):
    boxes = joined(left, right, cut)
    current, finite = true_cut(refs, cut), true_cut(measured, cut)
    for (reference, error), truth, got in zip(boxes, current, finite, strict=True):
        assert reference.contains(truth) and error.contains(got - truth)
    ub = [error.magnitude() for _, error in boxes] + [0]
    lb = [reference.lower_magnitude() for reference, _ in boxes] + [floor]
    observed = [abs(a - b) for a, b in zip(current, finite, strict=True)] + [0]
    amplitude = list(map(abs, current)) + [floor]
    assert recorded == dict(bound=max(ub), anchor=max(lb), truth=max(observed),
                            amplitude=max(amplitude))
    data = {}
    for divisor in DIVISORS:
        exact = optimal_exact(ub, lb, observed, amplitude, divisor)
        assert exact is None or len(boxes) not in exact
        data[divisor] = dict(uncertain=len(fail(ub, max(lb), divisor)),
                             forced=len(fail(ub, max(amplitude), divisor)),
                             rejected=len(fail(observed, max(amplitude), divisor)),
                             min_queries=None if exact is None else len(exact))
    return data


def replay(raw, unit, source, floor):
    left_ref, left_finite = receive(raw[0], (), unit)
    left = first_boxes(raw[0], left_ref, left_finite, unit)
    data = []
    half = len(raw[0])
    for mask in source["fixed_masks"]:
        if not mask:
            continue
        key = ",".join(map(str, mask))
        selected = tuple(i - half for i in mask)
        right_ref, right_finite = receive(raw[1], selected, unit)
        right = bound_receiver(raw[1], selected, GROUP, "dyadic", unit)
        ref = left_ref, right_ref
        finite = left_finite, right_finite
        stored = source["quality"]["shared/0"][key]["metrics"]
        rows = {cut: cut_records(left, right, ref, finite, floor, stored[cut], cut)
                for cut in CUTS}
        data.append(dict(mask=mask, cuts=rows))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=(0, 1), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(PROTOCOL.read_bytes())
    verified = files(spec)
    source = {(s["call"], s["temporal_pair"], s["position"]): s
              for s in read_archive(PRIOR)["cases"]}
    results = []
    for layer, call in spec["pairs"][args.phase::2]:
        kernels, unit = wan_weights(verified[f'{spec["weights"]}/layer{layer:03d}-weights.npz'],
                                    spec["outputs"])
        descriptor = weight_descriptors(kernels, [GROUP])
        windows = verified[f'{spec["capture"]}/samples/call-{call:04d}.npz']
        floor = 1 << (spec["amplitude_floor_power"] - unit)
        for pair, pos, frames in wan_sources(windows, spec["positions"]):
            raw = packets(frames, kernels, descriptor, [GROUP])
            cases = replay(raw, unit, source[call, pair, pos], floor)
            results.append(dict(layer=layer, call=call, temporal_pair=pair, position=pos,
                                masks=cases))
        print("checked archived cut totals", call, flush=True)
    assert len(results) == 12 and all(len(r["masks"]) == 5 for r in results)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"wan-phase-{args.phase}.json.gz").write_bytes(
        gzip.compress(json.dumps(results, allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
