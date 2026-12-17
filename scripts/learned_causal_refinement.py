"""Price causal codec length notices and exact decodes on a learned feed trace."""

import argparse
import gzip
from itertools import product
import json
from pathlib import Path

from causal_operand_refinement import CodecProfile, controls, simulate
from int4_operand_refinement import study as int4_study
from learned_operand_link import decisions, feed_calendar, reclaim, scheduled
from learned_protected_cohorts import releases
from ltx_causal_refinement import study as convolution
from ltx_resident_context_replay import ROOT, parent
from reserved_operand_extension import split_reserve


SOURCE = ROOT / "reports/statistics/2026-12-17-protected-cohort-schedule"
PRIOR = ROOT / "reports/statistics/2026-12-17-operand-link-reservation"
COSTS = ((0, 0), (1, 1), (1, 2), (1, 4), (4, 1), (4, 2), (4, 4))


def cohorts(selected, lengths, arrival, bandwidth, ticks, aligned, sideband, guard_delay):
    calendar = feed_calendar(releases(4, arrival), bandwidth, ticks, aligned)
    decision = {row: ready + guard_delay for row, ready in decisions(calendar, 128, 4, 2, 1).items()}
    # Preserve the numerical row order and test deterministic anchors at
    # indices 0, 12, 24 and 36 instead of only keeping favorable masks.
    for index in (0, 12, 24, 36):
        group = selected[index:index + 4]
        mask = tuple(next(v for v in pair["verdicts"]
                          if (v["low"], v["high"], v["divisor"]) == (0, 1, 64))["accepted"]
                     for pair in group)
        operands, keys = scheduled(calendar, mask, decision)
        suffixes = {i: lengths[group[row // 2]["right"]] for i, (row, _) in enumerate(keys)
                    if operands[i].eligible}
        yield index // 4, mask, calendar, operands, keys, suffixes


def costs(calendar, operands, keys, suffixes, bandwidth, ticks, aligned, sideband):
    prior = split_reserve(operands, suffixes, bandwidth, 2, aligned, sideband)
    prior_matrix = reclaim(calendar, prior, keys, ticks)
    costs = []
    for announce, decode in COSTS:
        config = CodecProfile(bandwidth, 2, announce, decode, aligned, sideband)
        options = {}
        for mode in ("lossless", "refine"):
            measured = simulate(operands, suffixes, config, mode)
            matrix = reclaim(calendar, measured, keys, ticks)
            assert all(operands[i].admitted for i in measured["narrow"])
            assert not measured["narrow"] or mode == "refine"
            assert measured["decoder_ticks"] == 2 * len(measured["exact"]) * decode
            options[mode] = {k: v for k, v in measured.items() if k != "arrivals"} | dict(matrix=matrix)
        costs.append(dict(announce=announce, decode=decode, results=options))
    return dict(known_length_zero_decode={k: v for k, v in prior.items() if k != "arrivals"} |
                dict(matrix=prior_matrix), costs=costs)


def experiment():
    source, source_identity = parent(SOURCE, "report.json.gz")
    previous, codec_identity = parent(PRIOR, "report.json.gz")
    lengths = {row["row"]: row["half_suffix_bytes"] for row in previous["extension"]["learned"]["rows"]}
    assert len(lengths) == 48
    records = []
    for arrival, rate, ticks, (aligned, sideband), delay in product(
            ("resident", "split"), (128, 256), (1, 4), ((False, False), (True, True)), (0, 4)):
        for index, mask, calendar, operands, keys, suffixes in cohorts(
                source["source"]["pairs"], lengths, arrival, rate, ticks, aligned, sideband, delay):
            metrics = costs(calendar, operands, keys, suffixes, rate, ticks, aligned, sideband)
            records.append(dict(arrivals=arrival, bandwidth=rate, issue_ticks=ticks, aligned=aligned,
                                sideband=sideband, guard_delay=delay, cohort=index, mask=mask,
                                wide_matrix=calendar["matrix"], wide_bytes=len(operands) * 512, **metrics))
    assert len(records) == 128
    return dict(learned=source_identity, codec=codec_identity, records=records)



def screen_study():
    source, _ = parent(SOURCE, "report.json.gz")
    previous, _ = parent(PRIOR, "report.json.gz")
    lengths = {row["row"]: row["half_suffix_bytes"] for row in previous["extension"]["learned"]["rows"]}
    records = []
    for arrival, rate, ticks, delay in product(("resident", "split"), (128, 256), (1, 4), (0, 4)):
        aligned = sideband = True
        config = CodecProfile(rate, 2, 1, 2, aligned, sideband, screen=True)
        for index, mask, calendar, operands, keys, suffixes in cohorts(
                source["source"]["pairs"], lengths, arrival, rate, ticks, aligned, sideband, delay):
            outputs = {}
            for mode in ("lossless", "refine"):
                measured = simulate(operands, suffixes, config, mode)
                matrix = reclaim(calendar, measured, keys, ticks)
                assert all(operands[i].admitted for i in measured["narrow"])
                outputs[mode] = {k: v for k, v in measured.items() if k != "arrivals"} | dict(matrix=matrix)
            records.append(dict(arrivals=arrival, bandwidth=rate, issue_ticks=ticks, guard_delay=delay,
                                cohort=index, mask=mask, wide=calendar["matrix"], results=outputs))
    assert len(records) == 64
    return records

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    results = dict(controls=checks, gemm=experiment(), convolution=convolution(), screening=screen_study(), int4=int4_study())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(results, allow_nan=False).encode(), mtime=0))
    print(f"Verified {checks} decoder controls and {len(results['gemm']['records'])} learned deadline profiles.")


if __name__ == "__main__":
    main()
