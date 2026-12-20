"""Compare oracle retry, resident-window floors and static attention service."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Calendar
from residual_layer_placement import ceil_div, groups as strips
from sana_late_denominator_quality import FAMILIES, quality
from sana_linear_head_calendar import CHANNELS, make_layouts, PHYSICAL_N, PROFILES, ROOT


REPORTS = ROOT / "reports" / "statistics"
CENTERED = REPORTS / "2026-12-20-sana-centered-score" / "result.json"
PROJECTION = REPORTS / "2026-12-20-sana-projection-bias" / "result.json"
HEADS = 36
TOKENS = 1024
ISSUE_BYTES = 256
RESULT_BYTES = 512
RHS_BYTES = 32 * 1024
GLOBAL_BYTES = 64 * 1024**2
WINDOWS = (64, 128, 256)


def workload(data, pattern, policy):
    failures = []
    unsupported = 0
    for i in range(TOKENS):
        rejected = []
        for h in range(HEADS):
            family = FAMILIES[h % len(FAMILIES)] if pattern == "mixed_heads" else pattern
            instance = data[family]["heads"][(h // len(FAMILIES)) % 4]
            # Rotate each group without changing the fixed sample allocation.
            case = instance[(i + 3 * h) % len(instance)]
            if not case[policy]:
                rejected.append(h)
                unsupported += not case["fallback_safe"]
        failures.append(tuple(rejected))
    return failures, unsupported


def packets(failures, policy):
    plan = defaultdict(list)
    for row, rejected in enumerate(failures):
        if policy == "active":
            selected = [rejected[a:b] for a, b in strips(len(rejected), 3)]
        else:
            width = 3 if policy == "fixed_triple" else 1
            for_group = defaultdict(list)
            for head in rejected:
                first = (head // width) * width
                for_group[tuple(range(first, first + width))].append(head)
            selected = list(for_group)
        for group in selected:
            missed = tuple(h for h in rejected if h in group)
            plan[group].append((row, len(missed)))
    assert sum(count for members in plan.values() for _, count in members) == sum(map(len, failures))
    return plan


def replay(failures, rates, variant):
    plan = packets(failures, variant)
    if not plan:
        return dict(ticks=0, policy=variant, packet_rows=0, programs=0, service={}, bytes={})
    cal = Calendar(*rates)
    cal.rates["argument"] = 256
    core = query = release = None
    for group, members in sorted(plan.items()):
        # Re-read BF16-matched Q and original score fragments. Strong optimistic
        # input assumptions: the original/centered scores are available in BF16
        # and a legal gather can synthesize zeros for accepted heads.
        rhs_data = len(group) * CHANNELS * (CHANNELS + 1) * 2
        scores = cal.add("dma", rhs_data, "wide_scores", core)
        build = cal.add("vector", 0, "wide_rhs_pack", scores, ticks=ceil_div(rhs_data // 2, 128))
        weights = cal.add("argument", RHS_BYTES, "wide_rhs_stage", build)
        core = cal.add("matrix", RHS_BYTES, "wide_program", weights, core)
        for start, stop in strips(len(members), 64):
            rows = stop - start
            heads = sum(hit for _, hit in members[start:stop])
            raw_query = cal.add("dma", heads * CHANNELS * 2, "wide_query", query)
            # One identity tag per gathered token; head masks follow the
            # packet map. Their construction for the real gate is unpriced.
            tags = cal.add("dma", rows * 2, "retry_row_ids", query)
            pack = cal.add("vector", 0, "wide_query_pack", raw_query, tags,
                           ticks=rows * ceil_div(len(group) * CHANNELS, 128))
            lhs = cal.add("argument", rows * ISSUE_BYTES, "wide_issue_stage", pack)
            core = cal.add("matrix", rows * ISSUE_BYTES, "wide_issue", core, lhs, release, ticks=rows)
            query = core
            returned = cal.add("result", rows * RESULT_BYTES, "wide_fp32", core)
            ratio = cal.add("vector", 0, "wide_quotient", returned, ticks=heads)
            release = cal.add("result", heads * CHANNELS * 2, "output_store", ratio)
            cal.add("vector", 0, "row_ready", release, ticks=0)

    best = min((cal.simulate(p) for p in PRIORITIES), key=lambda row: (row["finish"], row["policy"]))
    return dict(ticks=best["finish"], policy=variant, dispatch=best["policy"],
                packet_rows=sum(len(rows) for rows in plan.values()), programs=len(plan),
                service=best["service_by_resource"], bytes=dict(cal.bytes))


def ideal_packet_count(head_count):
    packets = ceil_div(head_count * (CHANNELS + 1), PHYSICAL_N)
    while head_count + max(0, head_count - 3 * packets) > 4 * packets:
        packets += 1
    return packets


def resident_floors(failures, rates, narrow, original_count):
    narrow_groups = narrow["groups"]
    # Reuse both score layouts in the argument store, and retain exact query
    # tiles only until the entire window has produced its decision.
    wide_groups = len(make_layouts(HEADS)[1][1])
    score_shadow = HEADS * CHANNELS * (CHANNELS + 1) * 4
    floors = []
    for window in WINDOWS:
        argument = (narrow_groups + wide_groups) * RHS_BYTES + score_shadow + window * (
            HEADS * (2 * CHANNELS + CHANNELS + 2) + 2 * ISSUE_BYTES
        )
        result = window * narrow_groups * RESULT_BYTES + 2 * window * RESULT_BYTES + 4 * HEADS * window
        assert argument <= 2 * 1024**2 and result <= 2 * 1024**2
        retry_programs = sum(len(packets(failures[a:b], "fixed_triple")) for a, b in strips(TOKENS, window))
        narrow_extra_program = (len(strips(TOKENS, window)) - 1) * narrow_groups
        floor = max(
            narrow["service_by_resource"]["matrix"] + original_count
            + (narrow_extra_program + retry_programs) * ceil_div(RHS_BYTES, rates[2]),
            narrow["service_by_resource"]["result"] + ceil_div(original_count * RESULT_BYTES, rates[1]),
            narrow["service_by_resource"]["vector"],
            narrow["service_by_resource"]["dma"],
        )
        floors.append(dict(window=window, operand_bytes=argument, live_result_bytes=result,
                           static_triple_programs=retry_programs, floor=floor))
    return floors


def comparison(data, rates, profile, projection):
    narrow = next(r for r in profile["scenarios"] if r["restore"] == "fused" and not r["observer"])
    wide = projection["end_to_end"]["bf16"]
    previous_cut = projection["end_to_end"]["preapproved_folded"]
    assert narrow["finish"] + min(r["finish"] for name, r in projection["best"].items() if name != "baseline") == previous_cut
    out = previous_cut - narrow["finish"]
    scenarios = []
    raw_shadow = HEADS * CHANNELS * (2 * TOKENS + (CHANNELS + 1) * 4)
    output = HEADS * CHANNELS * TOKENS * 2
    assert raw_shadow + output <= GLOBAL_BYTES
    for pattern in (*FAMILIES, "mixed_heads"):
        for policy in ("oracle", "denominator", "denominator_peak"):
            failures, unsupported = workload(data, pattern, policy)
            actual = sum(map(len, failures))
            lower_issues = sum(ideal_packet_count(len(row)) for row in failures)
            lower = max(narrow["service_by_resource"]["matrix"] + lower_issues,
                        narrow["service_by_resource"]["result"] + ceil_div(lower_issues * RESULT_BYTES, rates[1]),
                        narrow["service_by_resource"]["vector"], narrow["service_by_resource"]["dma"])
            for_fresh_shadow = max(lower, narrow["service_by_resource"]["dma"] + ceil_div(raw_shadow, rates[0]))
            tails = [replay(failures, rates, candidate) for candidate in ("fixed_triple", "active", "single")]
            best = min(tails, key=lambda row: (row["ticks"], row["packet_rows"]))
            assert actual == 0 or best["packet_rows"] >= lower_issues
            scenarios.append(dict(
                fixture=pattern, policy=policy, failures=actual, unsupported=unsupported,
                fallback_issue_floor=lower_issues, permissive_resource_floor=out + lower,
                fresh_shadow_floor=out + for_fresh_shadow,
                existing_raw_shadow=raw_shadow, best_total=previous_cut + best["ticks"],
                remaining_vs_bf16=wide - (previous_cut + best["ticks"]),
                tails=tails, resident_floors=resident_floors(failures, rates, narrow, lower_issues),
            ))
    return dict(rates=rates, bf16=wide, no_retry=previous_cut, folded_out=out, scenarios=scenarios)


def run():
    centered = REPORTS / "2026-12-20-sana-centered-score" / "result.json"
    old = json.loads(centered.read_bytes())
    projection = json.loads(PROJECTION.read_bytes())
    assert projection["parent_sha256"] == sha256(centered.read_bytes()).hexdigest()
    numerical = quality()
    assert projection["shape"]["M"] == TOKENS and projection["shape"]["K"] == HEADS * CHANNELS
    rates = PROFILES[0]
    profile = next(p for p in old["profiles"] if tuple(p["rates"]) == rates)
    projection_profile = next(p for p in projection["profiles"] if tuple(p["rates"]) == rates)
    return dict(status="complete", source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                quality=numerical, narrow=comparison(numerical["held"], rates, profile, projection_profile),
                wider_no_retry=[p["end_to_end"] for p in projection["profiles"] if tuple(p["rates"]) != rates])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, separators=(",", ":")) + "\n")
    for row in output["narrow"]["scenarios"]:
        print(row["fixture"], row["policy"], row["failures"], row["best_total"], row["fresh_shadow_floor"])


if __name__ == "__main__":
    main()
