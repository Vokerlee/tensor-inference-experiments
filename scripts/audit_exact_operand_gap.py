"""Audit exact fallback retention, rereads, and packed storage."""

import argparse
import gzip
from itertools import product
import json
from pathlib import Path
from random import Random

from audit_exact_gap_capacity_certificate import control_duals, targeted_cases
from exact_gap_recourse import learned_pairs, witness as recourse_witness
from exact_operand_gap import Gap, Service, exhaustive, menus, minimum
from learned_exact_operand_gap import source, study as learned


def controls():
    pinned = (Gap(0, 5, 256, None), Gap(1, 5, 256, None), Gap(2, 4, None, None))
    capped = 1024
    tight = Service()
    split = Service(lanes=(1, 2, 1))
    first = minimum(menus(pinned, tight, "codec"), capped, tight)
    second = minimum(menus(pinned, split, "codec"), capped, split)
    assert first["cost"] is None and second["cost"] == 2 * split.codec_cost
    assert max(second["resident"]) == capped and max(second["utilization"][1]) == 2

    rng = Random(20261217)
    cases = 360
    feasible = checked = codec_improves = scratch_reverses = 0
    for _ in range(cases):
        gaps = []
        for _ in range(3):
            start = rng.randrange(3)
            end = start + rng.randrange(2, 6)
            packed = rng.choice((None, 192, 256, 384, 512))
            backing_end = rng.choice((None, end - 1, end))
            gaps.append(Gap(start, end, packed, backing_end))
        delay = rng.randrange(1, 4)
        capacity = rng.choice((512, 640, 768, 896, 1024, 1152, 1280, 1536))
        scratch = rng.choice((512, 1024))
        results = {}
        for shared, mode in product((False, True), ("refill", "both")):
            service = Service(decode=delay, shared=shared, scratch=scratch)
            candidates = menus(gaps, service, mode)
            actual = minimum(candidates, capacity, service)["cost"]
            expected = exhaustive(candidates, capacity, service)
            assert actual == expected, (gaps, service, capacity, mode, actual, expected)
            results[shared, mode] = actual
            checked += 1
            feasible += actual is not None
        refill, both = (results[False, mode] for mode in ("refill", "both"))
        codec_improves += both is not None and (refill is None or both < refill)
        scratch_reverses += results[False, "both"] is not None and results[True, "both"] is None
    return dict(cases=cases, checked=checked, feasible=feasible, codec_improves=codec_improves,
                shared_infeasible=scratch_reverses,
                witness=dict(gaps=[vars(gap) for gap in pinned], capacity=capped, serial=first, parallel=second))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    study = {"controls": controls(), "certificates": targeted_cases(), "dual_controls": control_duals(), "learned": learned()}
    study["recourse"] = dict(witness=recourse_witness(), learned=learned_pairs(source()[0]["int4"]))
    target.mkdir(parents=True, exist_ok=False)
    (target / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(study, allow_nan=False).encode(), mtime=0))
    print({key: value for key, value in study["controls"].items() if key != "witness"}, flush=True)


if __name__ == "__main__":
    main()
