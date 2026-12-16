"""Replay RMS-certified encodings in a finite panel-major convolution schedule."""

import argparse
from collections import Counter
from functools import cache
import gzip
import io
from itertools import product
import json
from math import isqrt
from pathlib import Path
from zipfile import ZipFile

from conv_panel_lifetime import PROTOCOL as PIPELINE_PROTOCOL, epochs
from learned_column_observer_inputs import ROOT, checked
from ltx_causal_normalized_codes import (CAPTURE_PROTOCOL, LEVELS, combined, fit4, fixed_codes,
                                        loaded, moment, polynomial, safe_suffix, select_panel)
from ltx_causal_normalized_codes import PROTOCOL as FORMAT_PROTOCOL


PROTOCOL = ROOT / "data/ltx-lookahead-live-state-20261216/protocol.json"
ARCHIVE = "reports/statistics/2026-12-16-ltx-causal-normalized-codes/evidence.zip"
POLICIES = ("exact", "immediate", "raw_next", "encoded_next", "hybrid_next")


def minimum_floor(moments, epsilon, k):
    """Smallest nonnegative integer suffix-energy floor that certifies."""
    assert moments[2]+epsilon >= 0
    if safe_suffix(moments, epsilon, k):
        return 0
    a, b, c = polynomial(moments, epsilon, k)
    delta = b*b-4*a*c
    assert delta > 0
    root = isqrt(delta)
    upper = root+(root*root != delta)
    bound = -(-(-b+upper)//(2*a))
    assert bound > 0
    assert safe_suffix(moments, epsilon, k, bound)
    assert not safe_suffix(moments, epsilon, k, bound-1)
    return bound


def frontier(thresholds):
    kept = []
    for code, threshold in enumerate(thresholds):
        if not kept or threshold < thresholds[kept[-1]]:
            kept.append(code)
    assert thresholds[kept[-1]] == 0
    return tuple(kept)


def plan(panels, tail, epsilon, k):
    state = (0, 0, 0)
    decision = []
    for index, panel in enumerate(panels):
        proposals = [combined(state, candidate) for candidate in panel]
        thresholds = [minimum_floor(q, epsilon, k) for q in proposals]
        menu = frontier(thresholds)
        next_energy = panels[index+1][-1][0] if index+1 < len(panels) else tail
        chosen = next(j for j in menu if thresholds[j] <= next_energy)
        assert chosen == next(j for j, t in enumerate(thresholds) if t <= next_energy)
        decision.append((chosen, menu))
        state = proposals[chosen]
    return tuple(decision)


def controls():
    cases = 0
    for thresholds in product(range(8), range(8), (0,)):
        menu = frontier(thresholds)
        for energy in range(8):
            assert next(j for j in menu if thresholds[j] <= energy) == next(
                j for j, t in enumerate(thresholds) if t <= energy)
            cases += 1
    assert frontier((4, 6, 0)) == (0, 2)
    assert frontier((8, 1, 0)) == (0, 1, 2)
    return cases


def row_plans(cfg):
    """Build choices in actual arrival order, including reversed stripes."""
    capture = json.loads(CAPTURE_PROTOCOL.read_bytes())
    codec = json.loads(FORMAT_PROTOCOL.read_bytes())
    with ZipFile(io.BytesIO(checked(ARCHIVE, cfg["rows_sha256"]))) as mapped:
        rows = [json.loads(row) for row in mapped.read("rows.jsonl").splitlines()]
    saved = {(r["resolution"], r["region"], r["site"]): item["modes"]
             for item in rows for r in (item["source"],) if r["call"] == 0}
    panel = capture["panel"]
    grid = capture["epsilon_denominator"]
    epsilon = capture["channels"] << (2*capture["grid_bits"])
    result = []
    for path, meta in capture["archives"].items():
        if meta["call"] != 0:
            continue
        for region, site, exact, x in loaded(meta, path, capture["grid_bits"]):
            p = [x[j:j+panel] for j in range(0, len(x), panel)]
            table = [[moment(v, fit4(v, codec["int4_limit"], codec["scale_significand_bits"]), grid),
                      moment(v, fixed_codes(v, LEVELS[1], capture["grid_bits"]), grid),
                      moment(v, v, grid)] for v in p]
            widths = (panel//2+codec["fitted_scale_bytes"], panel+1, panel*exact)
            for reverse in (False, True):
                ordered = table[::-1] if reverse else table
                *prefix, last = ordered
                tail = last[-1][0]
                for k in cfg["tolerance_denominators"]:
                    robust = select_panel(prefix, tail, epsilon, k, widths, "robust")[2]
                    lookahead = plan(prefix, tail, epsilon, k)
                    if not reverse:
                        previous = saved[meta["resolution"], region, site]
                        assert robust == previous[f"{k}/robust_fitted"]["options"]
                        assert [code for code, _ in lookahead] == previous[f"{k}/lookahead_fitted"]["options"]
                    result.append((k, reverse, widths, tuple(robust), lookahead))
    assert len(result) == len(saved)*2*len(cfg["tolerance_denominators"])
    return result


def row_trace(policy, raw, moments, widths, immediate, delayed):
    """Upper bound within a wave and committed bytes at each panel boundary."""
    resident = pending = 0
    pending_raw = False
    pending_choice = 0
    trace = []
    for k in range(len(immediate)+1):
        previous = resident+pending
        peak, work = previous, 0
        if pending:
            if pending_raw:
                # Materialize the chosen payload before releasing the raw copy.
                peak = max(peak, previous+widths[pending_choice])
                work += 1
            resident += widths[pending_choice]
            pending = 0
        if k == len(immediate):
            work += len(immediate)+1
            return (*trace, (previous, peak, 0, work))
        selection, menu = delayed[k]
        if policy == "exact":
            resident += widths[-1]
        elif policy == "immediate":
            resident += widths[immediate[k]]
            work += 2
        elif len(menu) == 1:
            resident += widths[selection]
            work += 2
        else:
            encoded = sum(widths[j] for j in menu)
            pending_raw = policy == "raw_next" or (policy == "hybrid_next" and raw < encoded)
            pending = raw if pending_raw else encoded
            pending_choice = selection
            work += 2 if pending_raw else 2+sum(j < len(widths)-1 for j in menu)
        if k == 0 and policy != "exact":
            resident += moments
        peak = max(peak, resident+pending)
        trace.append((previous, peak, resident+pending, work))
    raise AssertionError("Final panel was not released")


def cohort_ledger(traces, phases, units, cohort, reverse):
    """Aggregate row transitions at outgoing-wave granularity."""
    values = traces[reverse]
    ledger = []
    for panel in range(phases):
        for start in range(0, units*12, cohort*12):
            rows = [values[i % len(values)][panel] for i in range(start, start+cohort*12)]
            before, peak, after, work = map(sum, zip(*rows, strict=True))
            ledger.append((peak-before, after-before, work))
    return ledger


def schedule(pipe, cfg, mode, stripe, calls, cohort, work_tokens, ledgers):
    """Reuse the five producer epochs, delaying final writes to release."""
    units = stripe*calls
    word_size = pipe["token_bytes"]
    format_units = pipe["formats"][cfg["weight_format"]]
    basis = 27 if mode == "direct" else 48
    weight_fill = basis*format_units
    generation = pipe["operations_per_mixed_panel"] if mode == "mix" else 0
    resident = (basis+(32 if mode == "mix" else 0))*format_units*word_size
    stages = list(epochs(mode, units, cohort))
    arg_stage = max(row[3] for row in stages)
    arg_peak = resident+arg_stage
    double_fit = 2*resident+arg_stage <= pipe["argument_bytes"]
    if double_fit:
        arg_peak += resident
    now = weight_fill+generation
    result_peak = live = operations = 0
    first = None
    for stripe_id in range(16//stripe):
        waves = iter(ledgers[bool(stripe_id % 2)])
        for ordinal in range(8):
            # Alternating panel order reuses the context at stripe boundaries.
            weight = weight_fill if ordinal < 7 else 0
            material = generation if ordinal < 7 else 0
            for link, array, vector, _, result, outgoing in stages:
                peak = 0
                if outgoing:
                    peak, change, work = next(waves)
                    operations += work
                    vector += work_tokens*work
                    link -= 2*outgoing
                    if ordinal == 7:
                        link += 16*outgoing
                result_peak = max(result_peak, result+live+peak)
                duration = max(link, array, vector)
                if double_fit:
                    translate = min(duration-vector, material) if weight == 0 else 0
                    material -= translate
                    weight -= min(duration-link, weight)
                now += duration
                if outgoing:
                    live += change
                    assert live >= 0
                    if ordinal == 7 and first is None:
                        first = now
            now += weight+material
        assert live == 0 and next(waves, None) is None
    return dict(result_peak=result_peak, argument_peak=arg_peak, elapsed=now, first_ready=first,
                vector_actions=operations,
                fits=arg_peak <= pipe["argument_bytes"] and result_peak <= pipe["result_bytes"])


def evaluate(cfg, pipe, rows):
    fixed_controls = controls()
    traces = {}
    pending_counts = Counter()
    for tolerance, reverse, widths, immediate, delayed in rows:
        for raw, policy in product(cfg["raw_scalar_bytes"], POLICIES):
            trace = row_trace(policy, 128*raw, cfg["moment_state_bytes"], widths, immediate, delayed)
            assert trace[0][0] == trace[-1][2] == 0
            assert all(old[2] == new[0] for old, new in zip(trace, trace[1:]))
            assert all(peak >= max(before, after) for before, peak, after, _ in trace)
            traces.setdefault((tolerance, raw, policy), {}).setdefault(reverse, []).append(trace)
            if policy == "hybrid_next":
                for _, menu in delayed:
                    if len(menu) > 1:
                        key = "raw" if sum(widths[j] for j in menu) > 128*raw else "menu"
                        pending_counts[f"{tolerance}/{raw}/{key}"] += 1

    @cache
    def ledgers(tolerance, raw, policy, stripe, calls, cohort):
        t = traces[tolerance, raw, policy]
        return {rev: cohort_ledger(t, 8, stripe*calls, cohort, rev) for rev in (False, True)}

    results = []
    for mode, stripe, calls, cohort, k, raw, work, policy in product(
            cfg["modes"], cfg["stripe_sites"], cfg["calls"], cfg["cohorts"],
            cfg["tolerance_denominators"], cfg["raw_scalar_bytes"], cfg["vector_work_tokens"], POLICIES):
        if stripe*calls % cohort:
            continue
        result = schedule(pipe, cfg, mode, stripe, calls, cohort, work,
                          ledgers(k, raw, policy, stripe, calls, cohort))
        results.append(dict(mode=mode, stripe=stripe, calls=calls, cohort=cohort, tolerance=k,
                            raw_bytes=raw, work=work, policy=policy, **result))
    return dict(controls=fixed_controls, choices=pending_counts, cases=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    cfg = json.loads(PROTOCOL.read_bytes())
    pipe = json.loads(PIPELINE_PROTOCOL.read_bytes())
    output = evaluate(cfg, pipe, row_plans(cfg))
    target.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(output, separators=(",", ":"), sort_keys=True).encode()
    (target/"cases.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(json.dumps(dict(cases=len(output["cases"]), controls=output["controls"],
                          choices=output["choices"]), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
