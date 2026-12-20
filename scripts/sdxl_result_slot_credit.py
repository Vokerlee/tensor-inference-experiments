"""Price a last-reader release of a shared BF16 output slot in SDXL."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from sdxl_groupnorm_prefix_window import CreditCalendar, RESULT_CAPACITY
from sdxl_prefix_queue_observation import ARCHIVE, DEPENDENCY, SOURCE_CHANNELS, run, signature
from sdxl_shortcut_layer_calendar import CHUNK, PACKED_WORD, TILE


NEIGHBOR = TILE * PACKED_WORD
OBSERVE = 16
EXTENT = RESULT_CAPACITY - NEIGHBOR


@dataclass(frozen=True)
class Credit:
    ready_at: int
    inspect: int = 0
    hold: int = 0

    calendar = CreditCalendar
    base_capacity = EXTENT

    def release(self, cal):
        # The independent consumer's ready time models an exogenous
        # producer. Its last read of one shortcut N128 output stripe
        # contends on the same result bank as both Conv2 outputs.
        cal.rates["clock"] = 1
        ready = cal.add("clock", 0, "neighbor_ready", ticks=self.ready_at)
        return cal.add("result", NEIGHBOR, "neighbor_last_read", ready)


def address_contract(case):
    single = case["best"]["single"]["result_peak"]
    pair = case["best"]["pair_resident"]["result_peak"]
    alignment = CHUNK * PACKED_WORD
    addresses = dict(base=[0, single], extension=[single, pair], neighbor=[EXTENT, RESULT_CAPACITY])
    assert all(offset % alignment == 0 for bounds in addresses.values() for offset in bounds)
    assert single <= EXTENT < pair <= RESULT_CAPACITY
    return addresses


def relative_choice(regular, full, leased):
    # One common static allocation and issue priority must be selected
    # across the release scenarios. Every scenario gets the same neighbor.
    excess = [full[label][regular]["finish"] - leased[label]["finish"] for label in full]
    return max(excess), sum(excess), regular


def evaluate(contract, prior):
    dma, tails = prior["dma"], prior["tails"]
    address = address_contract(prior)
    compact = (2, (0, tails - 1), (False, False), False, False, True)
    low = (2, (0,), (False,), False, False, False)
    spill = (2, (0, tails - 1), (False, True), False, False, False)
    choices = (low, compact, spill)
    ref = run(contract, dma, tails, compact, credit=Credit(0, OBSERVE), priorities=("fifo",))
    gate = ref["events"]["credit_guard"][1]
    fixtures = {"early": 0, "near": gate + 4096, "late": gate + 32768}
    menu = sorted({signature(x) for x in prior["calendars"]} | {low, spill})
    branch_rows = {}
    all_rows = {}
    for label, tick in fixtures.items():
        by_plan_policy = {}
        for layout in menu:
            for priority in ("fifo", "critical", "drain"):
                row = run(contract, dma, tails, layout, credit=Credit(tick), priorities=(priority,))
                if row is not None:
                    by_plan_policy[(layout, priority)] = row
        all_rows[label] = by_plan_policy
        branches = [run(contract, dma, tails, template, credit=Credit(tick, OBSERVE),
                        priorities=("fifo",)) for template in choices]
        assert all(row is not None for row in branches)
        assert len({r["events"]["credit_prefix_sha256"] for r in branches}) == 1
        for row in (*by_plan_policy.values(), *branches):
            events = row["events"]
            start, end = events["neighbor_last_read"]
            assert tick <= start and end - start == 1024
            if len(row["admissions"]) == 2 and row["spilled"] == (False, False):
                assert end <= events["second_result_credit"][0]
            if any(row["spilled"]):
                # Full FP32 panel spill and restore were charged by replay.
                assert row["parked"] <= 524288
        branch_rows[label] = branches

    assert all(set(rows) == set(all_rows["early"]) for rows in all_rows.values())
    oracle = {label: min(rows.values(), key=lambda r: r["finish"]) for label, rows in all_rows.items()}
    static = min(all_rows["early"], key=lambda key: relative_choice(key, all_rows, oracle))
    # Freeze the fallback and wait budget using uncontended work.
    # A busy lease can select a branch that does not borrow its address.
    fallback = min((0, 2), key=lambda k: branch_rows["early"][k]["finish"])
    wait_budget = max(0, prior["best"]["single"]["finish"] - ref["finish"])
    results = {}
    for label, branches in branch_rows.items():
        observed_free = branches[0]["events"]["neighbor_last_read"][1] <= branches[0]["events"]["credit_guard"][1]
        decision = 1 if observed_free else fallback
        fixed = all_rows[label][static]
        timed = branches[decision]
        if not observed_free and wait_budget:
            # This replay of the timeout branch supplies only the events
            # visible before the timeout. A locally released owner emits
            # its completion event regardless of the following route.
            pending = Credit(fixtures[label], OBSERVE, wait_budget)
            stop = run(contract, dma, tails, choices[fallback], credit=pending, priorities=("fifo",))
            events = stop["events"]
            now = events["credit_guard"][1]
            retired = events["neighbor_last_read"][1]
            assert events["credit_decision"][1] == now + wait_budget
            if retired <= now + wait_budget:
                assert retired > now
                timed = run(contract, dma, tails, compact,
                            credit=Credit(fixtures[label], OBSERVE, retired - now), priorities=("fifo",))
                assert timed["events"]["neighbor_last_read"][1] == retired
                assert timed["events"]["second_result_credit"][0] >= retired
            else:
                timed = stop
                assert timed["events"]["credit_decision"][1] < retired
        answer = dict(clock_release=fixtures[label], free=observed_free, choice=decision,
                      causal=branches[decision]["finish"], timed=timed, static=fixed, oracle=oracle[label],
                      branches=branches)
        results[label] = answer
        print(tails, dma, label, observed_free, [x["finish"] for x in branches],
              fixed["finish"], fixed["admissions"], fixed["spilled"], oracle[label]["finish"],
              oracle[label]["admissions"], oracle[label]["spilled"], "wait", wait_budget, timed["finish"], flush=True)
    assert branch_rows["near"][0]["events"]["credit_prefix_sha256"] == branch_rows["late"][0]["events"]["credit_prefix_sha256"]
    return dict(dma=dma, tails=tails, original=prior["best"], address=address,
                commands=len(menu), legal_policies=len(all_rows["early"]), decision_gate=gate, wait_budget=wait_budget,
                results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dma", type=int, required=True, choices=(32, 128))
    parser.add_argument("--tails", type=int, required=True, choices=(2, 4))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = ARCHIVE.read_bytes()
    source = DEPENDENCY.read_bytes()
    cut, = (c for c in json.loads(source)["cases"] if c["k"] == SOURCE_CHANNELS)
    contract = next(c for c in cut["contracts"] if c["order"] == "channel_first")
    case, = (case for case in json.loads(prior)["results"]
             if case["dma"] == args.dma and case["tails"] == args.tails)
    result = evaluate(contract, case)
    args.output.write_text(json.dumps(dict(parent=sha256(prior).hexdigest(),
                                           dependency=sha256(source).hexdigest(), data=result),
                                      separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
