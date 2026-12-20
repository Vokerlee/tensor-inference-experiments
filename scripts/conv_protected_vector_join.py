"""Pay source retention and the late vector join when selecting a precision plan."""

import argparse
import gzip
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

from conv_cohort_service import EMPTY
from conv_observed_error_scale import FLOOR
from conv_result_release_granularity import step
from conv_vector_join import (
    PROTOCOL, action_envelopes, bounds, readout_reference, reference_box, sources,
)


ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "reports/statistics/2026-12-16-conv-vector-join/evidence.zip"
JOIN_BYTES = 2048
JOIN_DRAIN = 12
RAW_ACQUIRE = 16
RAW_TILE_BYTES = 16 * 1024
PREFIXES = (0, 1, 2)
METHODS = ("scalar", "coordinate", "receiver", "oracle")
# Bank-only lower estimate, light vector tail, and one 128-lane pass
# over every 256-lane direct (36) and transformed (16) operand packet.
ESTIMATES = (0, 16, 104)


def slot_check(plan, capacity):
    return capacity >= (10_240 if plan[0] == "winograd" else 512)


def produce(state, plan, limits, rate, prefetched=None):
    if not slot_check(plan, limits[1]):
        return None
    return step(state, plan, limits, rate, prefetched=prefetched, join_update=True)[0]


def timings(menus, choice, limits, rate, prefix, observer_ticks):
    state = EMPTY
    for i in range(prefix):
        state = produce(state, menus[i][choice[i]]["plan"], limits, rate)
        if state is None:
            return None
    suffix = len(choice) - prefix
    slots = limits[0]
    # The observer's bank scan is on the same input port. Keep a prefix
    # of the scanned suffix, so the first selected producer has a slot.
    # An unretained scan tile still reserves one complete raw slot.
    kept = min(suffix, slots if suffix <= slots else slots - 1)
    scan_start = max(state[0], state[4], state[6] if observer_ticks else 0)
    if suffix:
        gate = max(state[6], scan_start + suffix * (RAW_ACQUIRE + observer_ticks))
        # Elevate the common bank / prepare / matrix start constraints.
        # The retained prefix was already fetched during the scan.
        state = (gate, max(state[1], gate), state[2], state[3], max(state[4], gate),
                 state[5], max(state[6], gate), state[7], state[8])
    else:
        gate = scan_start
    for i in range(prefix, len(choice)):
        state = produce(state, menus[i][choice[i]]["plan"], limits, rate,
                        prefetched=gate if i - prefix < kept else None)
        if state is None:
            return None
    return dict(last=state[6] + JOIN_DRAIN, choice=choice, exact_prefix=prefix,
                observed=suffix, source_reads=len(choice) + suffix - kept, observation_ready=gate)


def best_exact(menus, limits, rate):
    choices = [[i for i, a in enumerate(tile) if a["prefix"] == 0] for tile in menus]
    candidates = (timings(menus, choice, limits, rate, len(menus), 0)
                  for choice in product(*choices))
    return min((r for r in candidates if r is not None), key=lambda r: r["last"])


def reference_for_uncommitted(boxes, exact, signs, prefix):
    partly_known = [tuple((value, value) for value in exact[i]) if i < prefix else boxes[i]
                    for i in range(len(boxes))]
    bound, ref = readout_reference(partly_known, exact, signs)
    # The first tiles have already committed their exact matrix and ReLU
    # outputs. No additional matrix operation is used by this observer.
    return bound, ref, max(4 * FLOOR, max(lo for lo, _ in bound))


def compare(group, menus, envelopes, boxes, originals, readouts, rates, parent):
    results = []
    exact_rows = [item["reference"] for item in originals]
    reference = {
        (prefix, name): reference_for_uncommitted(boxes, exact_rows, signs, prefix)
        for prefix in PREFIXES for name, signs in readouts.items()
    }
    # Preserve the finite choice set. Faster options with known future
    # exact error are a timing ceiling, not runtime admissions.
    allowed = {}
    for prefix in PREFIXES:
        choices = [[i for i, a in enumerate(tile) if j >= prefix or a["prefix"] == 0]
                   for j, tile in enumerate(menus)]
        for choice in product(*choices):
            observed = [select[i] for select, i in zip(envelopes, choice, strict=True)]
            for name, signs in readouts.items():
                box, exact, scale = reference[prefix, name]
                numbers = bounds(observed, signs, box, exact)
                for method, value in zip(METHODS, numbers, strict=True):
                    # The true receiver tolerance is unchanged. For the
                    # oracle use the actual reference scale, rather than a
                    # conservative runtime estimate of that scale.
                    compare_scale = max(4 * FLOOR, max(exact)) if method == "oracle" else scale
                    if value * parent["denominator"] <= compare_scale:
                        allowed.setdefault((prefix, name, method), []).append(choice)

    # An exactly repeated capacity provides the shared-result placement.
    # The separate 2 KiB reservation is a distinct, explicitly charged
    # alternative, with its own strong all-wide competitor.
    layouts = (("shared_join", parent["result_budget_bytes"] - JOIN_BYTES),
               ("separate_join", parent["result_budget_bytes"]))
    for label, capacity in layouts:
        limits = parent["input_slots"], capacity, "both"
        for rate in rates:
            fixed = best_exact(menus, limits, rate)
            # Choose the exact initial path from static geometry and ports,
            # before using values or labels for any unobserved tile. Freeze
            # the number of early tiles at two in the realizable policy.
            early = {p: best_exact(menus[:p], limits, rate)["choice"] if p else ()
                     for p in PREFIXES}
            cache = {}
            reports = {}
            for name in readouts:
                table = {}
                for estimate in ESTIMATES:
                    variants = {}
                    for method in METHODS:
                        trials = []
                        best_by_prefix = {}
                        for prefix in PREFIXES:
                            gate = estimate if method != "oracle" else 0
                            # An oracle receives the labels before the first
                            # read, so it only needs the zero-prefix menu.
                            if method == "oracle" and prefix:
                                continue
                            for choice in allowed.get((prefix, name, method), ()):
                                if method != "oracle" and choice[:prefix] != early[prefix]:
                                    continue
                                key = (prefix, gate, choice, method == "oracle")
                                if key not in cache:
                                    start = len(menus) if method == "oracle" else prefix
                                    cache[key] = timings(menus, choice, limits, rate, start, gate)
                                trial = cache[key]
                                if trial is not None:
                                    trials.append(trial)
                                    cost = (trial["last"], trial["source_reads"])
                                    existing = best_by_prefix.get(prefix)
                                    if existing is None or cost < (existing["last"], existing["source_reads"]):
                                        best_by_prefix[prefix] = trial
                        selected = min(trials, key=lambda a: (a["last"], a["source_reads"], a["choice"]),
                                       default=None)
                        # The causal route has already paid for its scan.
                        # Rejecting narrowing runs an exact suffix under
                        # that same gate, without recovering the scan time.
                        frozen = best_by_prefix.get(0 if method == "oracle" else 2)
                        variants[method] = dict(selected=selected, realizable=frozen,
                                                fixed_prefixes=best_by_prefix,
                                                chosen=min((r for r in (selected, fixed) if r is not None),
                                                           key=lambda item: (item["last"], item["observed"])))
                        if method == "oracle":
                            assert variants[method]["chosen"]["last"] <= fixed["last"]
                    table[estimate] = variants
                reports[name] = table
            results.append(dict(result_layout=label, result_bytes=capacity + JOIN_BYTES,
                                rate=rate, static=fixed, exact_prefix_path=early[2], decisions=reports))
    return dict(keys=group["keys"], family=group["family"], results=results), allowed


def fixed_masks(menus, keys, paths, family):
    by_row = []
    for key, menu in zip(keys, menus, strict=True):
        labels = []
        for action in menu:
            trace = paths[key, family, action["path"]]
            selected = tuple(sorted(trace["order"][:action["prefix"]]))
            # A common plan fixes actual copy positions and the dispatch
            # shape. Keeping only the prefix length lets the warm inputs
            # choose a different mask before admission.
            mode, durations, deadlines, targets = action["plan"]
            labels.append((mode, selected, tuple(durations), tuple(deadlines), tuple(targets)))
        assert len(set(labels)) == len(labels)
        by_row.append(labels)
    return by_row


def common_controls(cohorts, limits, signs):
    """Best common fixed plan within each multi-cohort captured family."""
    covered = 0
    for members in cohorts.values():
        if len(members) < 2:
            continue
        covered += len(members)
        for sign in signs:
            common = set.intersection(*(set(valid[sign]) for _, _, valid in members))
            assert common
            for index, profile in enumerate(members[0][0]["results"]):
                layout = profile["result_layout"]
                cap = profile["result_bytes"] - JOIN_BYTES
                rate = profile["rate"]
                budget = limits, cap, "both"
                best = None
                for candidate in common:
                    planned = [timings(menus, valid[sign][candidate], budget, rate, len(menus), 0)
                               for _, menus, valid in members]
                    if any(row is None for row in planned):
                        continue
                    key = (max(row["last"] for row in planned), sum(row["last"] for row in planned), candidate)
                    if best is None or key < best[0]:
                        best = key, planned
                assert best is not None
                for member, trial in zip(members, best[1], strict=True):
                    result = member[0]["results"][index]
                    assert result["rate"] == rate and result["result_layout"] == layout
                    result.setdefault("common_fixed", {})[sign] = dict(trial, cases=len(members),
                                                                       candidate_count=len(common))
                for estimate in ESTIMATES:
                    tables = [row["results"][index]["decisions"][sign][estimate]["receiver"]["fixed_prefixes"]
                              for row, _, _ in members]
                    options = []
                    for prefix in PREFIXES:
                        execution = [table.get(prefix) for table in tables]
                        if all(item is not None for item in execution):
                            options.append(((max(r["last"] for r in execution),
                                             sum(r["last"] for r in execution), prefix), execution))
                    if options:
                        _, execution = min(options)
                        for (row, _, _), chosen in zip(members, execution, strict=True):
                            row["results"][index].setdefault("common_prefix", {}).setdefault(sign, {})[
                                estimate] = chosen
    return covered


def verify_legacy(menus, group, archived, limits, rate_list):
    assert group["keys"] == archived["keys"] and group["family"] == archived["family"]
    assert rate_list == archived["rates"]
    checked = 0
    for rate, result in zip(rate_list, archived["result"], strict=True):
        for scales in result.values():
            for methods in scales.values():
                for expected in methods.values():
                    if expected is None:
                        continue
                    state = EMPTY
                    for menu, arg in zip(menus, expected["selection"], strict=True):
                        state, _ = step(state, menu[arg]["plan"], limits, rate)
                    assert state[6] == expected["last"]
                    checked += 1
    return checked


def run():
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    parent, content, numeric, raw, original, paths = sources(spec)
    parent["denominator"] = spec["denominator"]
    with ZipFile(LEGACY) as capsule:
        archived = json.loads(gzip.decompress(capsule.read("summary.json.gz")))
    assert archived["protocol_sha256"] == sha256(protocol).hexdigest()
    backward_checks = 0
    out = []
    families = defaultdict(list)
    for group, previous in zip(content["cohorts"], archived["cohorts"], strict=True):
        keys = [tuple(key) for key in group["keys"]]
        family = group["family"]
        boxes = [reference_box(raw[key], numeric, family, spec["range_lanes"]) for key in keys]
        exact = [original[key, family] for key in keys]
        menus = group["menu"]
        envelopes = [
            action_envelopes(menu, row, box, {p: paths[key, family, p] for p in ("im2col", "winograd")})
            for key, menu, row, box in zip(keys, menus, exact, boxes, strict=True)
        ]
        rates = [row["rate"] for row in group["settings"] if row["layout"] == spec["layout"]]
        limit = parent["input_slots"], parent["result_budget_bytes"], spec["layout"]
        backward_checks += verify_legacy(menus, group, previous, limit, rates)
        row, allowed = compare(group, menus, envelopes, boxes, exact, spec["readouts"], rates, parent)
        fixed = fixed_masks(menus, keys, paths, family)
        valid = {name: {tuple(fixed[j][k] for j, k in enumerate(choice)): choice
                        for choice in allowed.get((0, name, "receiver"), ())} for name in spec["readouts"]}
        families[keys[0][0], family].append((row, menus, valid))
        out.append(row)
        print(row["keys"][0], family, len(row["results"]), flush=True)
    common_count = common_controls(families, parent["input_slots"], spec["readouts"])
    return dict(status="complete", protocol_sha256=sha256(protocol).hexdigest(),
                join_bytes=JOIN_BYTES, raw_tile_bytes=RAW_TILE_BYTES, cohorts=out,
                common_cohorts=common_count, verified_legacy=backward_checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
