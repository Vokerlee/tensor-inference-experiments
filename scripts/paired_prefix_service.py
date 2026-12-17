"""Price row pairing, observer work and a fallback issue deadline."""

from itertools import product

from learned_gemm_causal_scales import BANKS, BLOCKS, K, LANES, WORD, bank_reads, chunks


RATES = (128, 512, 2048)
METHODS = ("truth", "ideal_reference", "anchor_signed", "anchor_unsigned_error",
           "probe4", "probe8", "probe16", "anchor_tight", "tight_ideal_reference")


def issue(releases, ticks, clock=0):
    starts = []
    for ready in releases:
        start = max(clock, ready)
        starts.append(start)
        clock = start + ticks
    return tuple(starts), clock


def observer(tasks, rate):
    """Fit independent ready products on one work-conserving product station."""
    work_end = 0
    for ready, work in sorted(tasks):
        work_end = max(work_end, ready * rate) + work
    return -(-work_end // rate)


def service(prefix, shared, ticks, rate, slack, pack_ticks=2):
    # The pair shares the same banks. Replay consecutive one-row traces
    # without overlap, and then use the same wide prefix for both modes.
    _, raw = bank_reads(shared)
    shift = max(raw)
    words_by_block = K // WORD
    wide = [max(group) for group in chunks(raw, words_by_block // 2)]
    by_block = [max(group) for group in chunks(raw, words_by_block)]
    assert len(by_block) == BLOCKS
    prefix_reads = [wide[2 * block + half] + row_shift
                    for block, row_shift, half in product(range(prefix), (0, shift), (0, 1))]
    tail_reads = [wide[2 * block + half] + row_shift + slack
                  for block, row_shift, half in product(range(prefix, BLOCKS), (0, shift), (0, 1))]
    # A positive slack stress reserves more time on the unchanged wide
    # baseline and narrow route. It is an imposed issue window, not a
    # tweak to price only the protected fallback.
    _, prefix_end = issue(prefix_reads, ticks)
    wide_starts, wide_end = issue(tail_reads, ticks, prefix_end)
    first_tail_issue = wide_starts[0]
    scale = [max(raw) + row_shift + 1 for row_shift in (0, shift)]
    packed = [max(by_block[block] + row_shift, stamp) + pack_ticks
              for block, (row_shift, stamp) in product(range(prefix, BLOCKS), zip((0, shift), scale, strict=True))]
    narrow_reads = [max(ready, earliest) for ready, earliest in zip(packed, tail_reads[::2], strict=True)]
    _, narrow_end = issue(narrow_reads, ticks, prefix_end)
    paired_products = [(max(packed[2 * i:2 * i + 2]), 3 * K) for i in range(BLOCKS - prefix)]
    raw_products = [(ready + shift, 3 * WORD) for ready in raw[prefix * words_by_block:]]
    counts = dict(truth=0, ideal_reference=sum(work for _, work in paired_products))
    ready = dict(truth=0, ideal_reference=observer(paired_products, rate) + 1)

    prefix_norm = [(prefix_end, 3 * LANES)] if prefix else []
    anchor_jobs = [*paired_products, *raw_products, *prefix_norm]
    counts["anchor_signed"] = sum(work for _, work in anchor_jobs)
    ready["anchor_signed"] = observer(anchor_jobs, rate) + 1
    unsigned = [(t, work // 3 * 2) for t, work in paired_products]
    unsigned_jobs = [*unsigned, *raw_products, *prefix_norm]
    counts["anchor_unsigned_error"] = sum(work for _, work in unsigned_jobs)
    ready["anchor_unsigned_error"] = observer(unsigned_jobs, rate) + 1
    # The prefix already provides all prefix contributions at the probe
    # lanes. Only the exact tail products are additional matrix work.
    for count in (4, 8, 16):
        probe_reads = [(t + row_shift, WORD * count)
                       for t, row_shift in product(raw[prefix * words_by_block:], (0, shift))]
        probe_end = max(prefix_end, observer(probe_reads, rate))
        # Reserve one product server for the reference phase followed by
        # its Gram and the signed error observation. The order is fixed.
        probe_jobs = [(max(stamp, probe_end), work) for stamp, work in paired_products]
        probe_jobs.append((probe_end, 3 * count))
        name = f"probe{count}"
        counts[name] = sum(work for _, work in (*probe_reads, *probe_jobs))
        ready[name] = observer(probe_jobs, rate) + 1
    assert all(value >= ready["ideal_reference"] for key, value in ready.items() if key not in ("truth", "anchor_unsigned_error"))
    for target, original in (("anchor_tight", "anchor_signed"), ("tight_ideal_reference", "ideal_reference")):
        counts[target] = counts[original]
        ready[target] = ready[original]
    tail_values = K * (BLOCKS - prefix)
    result = dict(shared=shared, issue_ticks=ticks, rate=rate, window_stress=slack, prefix_end=prefix_end,
                  wide_end=wide_end, narrow_end=narrow_end, decision_deadline=first_tail_issue,
                  observer_ready=ready, observer_products=counts,
                  retained_bf16_tail_bytes=2 * tail_values,
                  paired_residual_payload_lanes=tail_values, raw_banks=BANKS)
    if prefix == BLOCKS - 1:
        row_one_deadline = wide_starts[2]
        jobs = [*raw_products, *prefix_norm, (packed[1], K)]
        check_ready = observer(jobs, rate) + 1
        # The optional sign arrives at prefix completion and consumes one
        # sideband tick. Never defer the first reserved issue of row one.
        sign_ready = prefix_end + 1
        narrow_one = max(narrow_reads[1], row_one_deadline) + ticks
        result["protected_first"] = dict(deadline=row_one_deadline, check_ready=check_ready,
                                         narrow_end=narrow_one, sign_ready=sign_ready,
                                         observer_products=sum(work for _, work in jobs))
    return result



def apply_policy(timings, accepted):
    return {method: (timings["narrow_end"] if accepted[method] and
                     timings["observer_ready"][method] <= timings["decision_deadline"] and
                     timings["narrow_end"] < timings["wide_end"] else timings["wide_end"])
            for method in METHODS}



def protected_choices(timing, pair):
    record = timing["protected_first"]
    rows = []
    for case in pair["protected_first"]["choices"]:
        sign = (case["low"], case["high"]) != (-1, 1)
        available = max(record["check_ready"], record["sign_ready"] if sign else 0)
        switch = (case["prefix"] and available <= record["deadline"] and
                  record["narrow_end"] < timing["wide_end"])
        guards = {}
        guards30 = {}
        for (guard, affordable), (mode30, affordable30) in zip(case["fixed"].items(), case["fixed30"].items(), strict=True):
            assert guard == mode30
            for service_ticks in (1, 2, 4, 8):
                timely = (switch and max(record["check_ready"] + service_ticks - 1,
                                         record["sign_ready"] if sign else 0) <= record["deadline"])
                guards[f"{guard}/{service_ticks}"] = record["narrow_end"] if timely and affordable else timing["wide_end"]
                guards30[f"{guard}/{service_ticks}"] = record["narrow_end"] if timely and affordable30 else timing["wide_end"]
        rows.append(dict(left=pair["left"], right=pair["right"], pairing=pair["pairing"],
                         divisor=case["divisor"], low=case["low"], high=case["high"],
                         chosen=record["narrow_end"] if switch else timing["wide_end"], fixed=guards, fixed30=guards30))
    return rows

def study(cases):
    results = []
    for case in cases:
        prefix = case["prefix"]
        for shared, ticks, rate, slack in product((False, True), (1, 4), RATES, (0, 8)):
            timings = service(prefix, shared, ticks, rate, slack)
            rows = []
            for pair in case["pairs"]:
                for budget in pair["decisions"]:
                    if (budget["low"], budget["high"]) != (-1, 1):
                        continue
                    chosen = apply_policy(timings, budget["accepted"])
                    assert all(timings["narrow_end"] <= time <= timings["wide_end"] for time in chosen.values()
                               if timings["narrow_end"] <= timings["wide_end"])
                    assert all(value >= chosen["truth"] for value in chosen.values())
                    rows.append(dict(left=pair["left"], right=pair["right"], pairing=pair["pairing"],
                                     divisor=budget["divisor"], chosen=chosen))
            record = dict(prefix=prefix, timing=timings, rows=rows)
            if "protected_first" in timings:
                record["protected_first"] = [row for pair in case["pairs"]
                                             for row in protected_choices(timings, pair)]
            results.append(record)
    assert len(results) == 72
    return results
