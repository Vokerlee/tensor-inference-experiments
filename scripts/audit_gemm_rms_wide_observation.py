"""Rebuild paid observations, prefix budgets and periodic timing certificates."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from audit_conv_credit_deletion import certify as certify_timing
from audit_conv_lend_period_witness import check as verify_lending
from audit_gemm_rms_periodic import masks_for, spectrum
from audit_streamed_rms_receiver import linear, residual_branch, residual_inputs
from conv_shared_join import cohort_inputs
from gemm_rms_periodic_program import compile_stream
from gemm_rms_wide_observation import PROTOCOL, ROOT, load_inputs


def verify_observations(program, narrow, observed, fee):
    start = program.tile_boundaries[-2]
    regions = [i for i in range(start, len(program.events)) if program.events[i].kind == "read"]
    assert len(regions) == 4
    bounds = regions + [len(program.events)]
    for tile, (first, last) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        stage = range(first, last)
        gather = [i for i in stage if program.events[i].kind == "observe"]
        encoders = [i for i in stage if program.events[i].kind == "cast_launch"]
        narrowed = (narrow // (2**tile)) % 2
        assert len(gather) == (observed // (2**tile)) % 2
        assert len(encoders) == 4 * narrowed
        if gather:
            collector, = gather
            assert program.events[collector].duration == fee
            assert (first, 0) in program.events[collector].parents
            assert all((collector, 0) in program.events[i].parents for i in encoders)


def verify_hardware(report, parent, spec, old, proposals, counts):
    previous = {tuple(x["setting"]): x["rows"] for x in old["hardware"]}
    policies = product(spec["observation_ticks"], parent["frame_slots"])
    timing = parent["replay"]
    grids = []
    floor_by_fee = {}
    for (fee, frames), entry in zip(policies, report, strict=True):
        state = (spec["vector_ports"], spec["converter_slots"], frames)
        assert entry["fee"] == fee and entry["setting"] == list(state)
        hardware = dict(parent, service=dict(parent["service"], observation=fee))
        grid = []
        for (narrow, observed), result in zip(proposals, entry["rows"], strict=True):
            assert (narrow, observed) == (result["mask"], result["observed"])
            program = compile_stream(narrow, state, timing["tile_count"], hardware, observed)
            verify_observations(program, narrow, observed, fee)
            graph, size, link = spectrum(program, timing)
            ratio = Fraction(*result["ratio"])
            certify_timing(graph, size, result["cycle"], result["potential"], ratio)
            assert link == result["link"]
            floor = max(ratio, link)
            key = state, narrow, observed
            if key in floor_by_fee:
                assert floor >= floor_by_fee[key]
                counts["monotone_cost_pairs"] += 1
            floor_by_fee[key] = floor
            counts["hardware_rows"] += 1
            counts["original_edges"] += len(graph)
            times = {}
            assert set(result["witness"]) == set(timing["calendars"])
            for calendar, witness in result["witness"].items():
                if witness is None:
                    times[calendar] = None
                    continue
                counts["periodic_events"] += verify_lending(program, witness, timing, calendar)
                counts["verified_witnesses"] += 1
                times[calendar] = Fraction(witness["period"], witness["patterns"])
                assert times[calendar] >= floor
            if fee == parent["service"]["observation"] and narrow == observed:
                ref = previous[state][narrow]
                assert result["ratio"] == ref["ratio"] and link == ref["link"]
                for calendar, value in times.items():
                    witness = ref["witness"][calendar]
                    assert witness is not None and value == Fraction(witness["period"], witness["patterns"])
                counts["matched_parent_rows"] += 1
            grid.append((floor, times))
        grids.append((fee, frames, grid))
    return grids


def numeric_sets(tiles, unit, k, proposals, counts):
    prior = masks_for(tiles, unit, k)
    rules = {name: [] for name in ("narrow_only", "prefix", "terminal")}
    beta = Fraction(4 * k * k - 1, 4 * k**4)
    eps = unit * sum(len(tile["center"]) for tile in tiles)
    reference = [sum(min(a * a, b * b) for a, b in tile["reference"] if a * b > 0) for tile in tiles]
    uncertainty = [sum(max(a * a, b * b) for a, b in tile["bounds"][4]) for tile in tiles]
    for index, (narrow, observed) in enumerate(proposals):
        chosen = [i for i in range(4) if (narrow >> i) & 1]
        observed_indices = [i for i in range(4) if (observed >> i) & 1]
        debt = [sum(uncertainty[j] for j in chosen if j <= i) for i in range(4)]
        credit = [beta * (eps + sum(reference[j] for j in observed_indices if j <= i)) for i in range(4)]
        counts["prefix_inequalities"] += len(debt)
        if debt[-1] <= credit[-1]:
            assert narrow in prior["exact"]
            rules["terminal"].append(index)
        if all(d <= c for d, c in zip(debt, credit, strict=True)):
            rules["prefix"].append(index)
            if narrow == observed:
                rules["narrow_only"].append(index)
        if narrow == observed:
            assert (index in rules["terminal"]) == (narrow in prior["pooled"])
    return rules


def verify_interval(interval, allowed, grid, calendar, proposals):
    lower = min(grid[i][0] for i in allowed)
    assert Fraction(*interval["lower"]) == lower
    ranked = [(grid[i][1][calendar], (proposals[i][1] ^ proposals[i][0]).bit_count(), i)
              for i in allowed if grid[i][1][calendar] is not None]
    if not ranked:
        assert interval["attained"] is None and interval["choice"] is None
        return lower, None
    value, _, choice = min(ranked)
    assert Fraction(*interval["attained"]) == value and interval["choice"] == choice
    return lower, value


def summarize(grids, periods, allowed, proposals, calendars, bits, totals):
    baseline_masks = {proposals[i][0] for i in allowed["narrow_only"]}
    for (fee, frames, grid), archived in zip(grids, periods, strict=True):
        label = f"{bits}/{fee}/{frames}"
        out = totals[label]
        donors = [i for i in allowed["prefix"] if proposals[i][0] != proposals[i][1]]
        old_choices = [i for i in allowed["prefix"] if proposals[i][0] in baseline_masks]
        new_choices = [i for i in allowed["prefix"] if proposals[i][0] not in baseline_masks]
        old_floor = min(grid[i][0] for i in old_choices)
        for calendar in calendars:
            row = archived[calendar]
            baseline, wide = verify_interval(row["narrow_only"], allowed["narrow_only"], grid, calendar, proposals)
            lower, prefix = verify_interval(row["prefix"], allowed["prefix"], grid, calendar, proposals)
            _, terminal = verify_interval(row["terminal"], allowed["terminal"], grid, calendar, proposals)
            new_witness = [grid[i][1][calendar] for i in new_choices if grid[i][1][calendar] is not None]
            out["comparisons"] += 1
            out["strict_prefix_win"] += prefix is not None and prefix < baseline
            out["attained_prefix_win"] += prefix is not None and wide is not None and prefix < wide
            out["new_mask_beats_old_floor"] += bool(new_witness) and min(new_witness) < old_floor
            out["donor_cannot_help"] += wide is not None and all(grid[i][0] >= wide for i in donors)
            out["terminal_strict_win"] += terminal is not None and terminal < lower


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    raw = PROTOCOL.read_bytes()
    spec, parent, previous = load_inputs(raw)
    numeric = json.loads((ROOT / parent["numerical_protocol"]).read_bytes())
    report = json.loads(gzip.decompress((directory / "summary.json.gz").read_bytes()))
    assert report["protocol_sha256"] == sha256(raw).hexdigest()
    proposals = [(narrow, measure) for narrow in range(16) for measure in range(16)
                 if all((measure >> i) & 1 for i in range(4) if (narrow >> i) & 1)]
    counts = Counter()
    grid = verify_hardware(report["hardware"], parent, spec, previous, proposals, counts)
    rules_counts, totals = Counter(), defaultdict(Counter)
    pos = numeric["gemm_positions"]
    unit = 1 << (302 + numeric["rms_epsilon_power"])
    for (_, n, cohort, _, _, captures, _), archived in zip(cohort_inputs(numeric), report["cohorts"], strict=True):
        assert archived["keys"] == cohort["keys"] and archived["family"] == cohort["family"]
        channels, outputs = n["channels_per_band"], n["active_outputs"]
        biases = [residual_inputs(x, outputs, pos, numeric["residual_multiplier"]) for x in captures]
        counts["cohorts"] += 1
        for bits, case in zip(parent["widths"], archived["cases"], strict=True):
            assert bits == case["bits"]
            tiles = [residual_branch(linear(x, cohort["family"], channels, outputs, numeric["range_lanes"], pos, bits), b)
                     for x, b in zip(captures, biases, strict=True)]
            allowed = numeric_sets(tiles, unit, parent["tolerance_denominator"], proposals, counts)
            assert allowed == case["allowed"]
            for name, ids in allowed.items():
                rules_counts[f"{bits}/{name}"] += len(ids)
                counts[f"{bits}/distinct_masks/{name}"] += len({proposals[i][0] for i in ids})
            summarize(grid, case["periods"], allowed, proposals, parent["replay"]["calendars"], bits, totals)
    assert rules_counts == report["counts"]
    verified = dict(counts=counts, totals=rules_counts, comparisons=totals)
    (directory / "audit.json").write_text(json.dumps(verified, indent=2, sort_keys=True) + "\n")
    print(json.dumps(verified, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
