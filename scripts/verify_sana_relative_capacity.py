"""Separate logical live words, address reservations and SRAM bank service."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from graph_deadline_screen import LiveValue, Task, anchor_memory, screen
from sana_residual_bank_last_read import PANELS, ROOT, ROWS, WORD, bank_map, calendars


PARENT = ROOT / "reports/statistics/2026-12-20-sana-residual-bank-last-read/result.json"
COUNT = PANELS * ROWS
LIMITS = (COUNT, COUNT + 1, COUNT + 2, COUNT + 4)
FIELDS = ("banks", "input_striping", "output_striping", "output_phase", "alias",
          "interval", "drains", "stages", "queue_limit")


def banks_of(plan):
    count = plan["banks"]
    source = bank_map(count, plan["input_striping"])
    sink = source if plan["alias"] else tuple((b + plan["output_phase"]) % count
                                             for b in bank_map(count, plan["output_striping"]))
    return source, sink


def dependencies(plan):
    """Use only the required per-stream order, rather than a traced schedule."""
    tasks = [Task("skip-ready", "preload", 1)]
    values = []
    ins, outs = banks_of(plan)
    for i, bank in enumerate(ins):
        projection, read = f"arrival-{i}", f"read-{i}"
        tasks.append(Task(projection, "producer", 1, release=i * plan["interval"]))
        previous = (f"read-{i - 1}",) if i else ()
        tasks.append(Task(read, f"bank-{bank}", 1, ("skip-ready", projection, *previous)))
        values.extend((LiveValue("skip-ready", (read,), WORD), LiveValue(projection, (read,), WORD)))
    for i, bank in enumerate(outs):
        read, write = f"read-{i}", f"write-{i}"
        previous = (f"write-{i - 1}",) if i else ()
        tasks.append(Task(write, f"bank-{bank}", 1, (read, *previous)))
        downstream = f"drain-{i}" if plan["drains"] else "end"
        values.extend((LiveValue(read, (write,), WORD), LiveValue(write, (downstream,), WORD)))
    if plan["drains"]:
        for i, bank in enumerate(outs):
            row, col = divmod(i, PANELS)
            needs = (f"drain-{i - 1}",) if col else (f"write-{(row + 1) * PANELS - 1}",)
            tasks.append(Task(f"drain-{i}", f"bank-{bank}", 1, needs))
    tasks.append(Task("end", "observer-free", 1, tuple(
        f"drain-{(row + 1) * PANELS - 1}" for row in range(ROWS)) if plan["drains"] else (f"write-{COUNT - 1}",)))
    return tasks, values


def search(plan, maximum=None):
    banks, inbound, outbound, phase, alias, spacing, drain, stage, queue = (plan[f] for f in FIELDS)
    return calendars(banks, (inbound, outbound, phase), alias, spacing, drain, stage, queue, live_limit=maximum)


def count_word_lifetimes(events, interval):
    """Reconstruct exact logical pressure from independent stream counters."""
    read = retired = peak = 0
    for tick, actions in enumerate(events):
        arrived = min(COUNT, tick // interval + 1)
        live = COUNT - retired + arrived - read
        peak = max(peak, live)
        read += sum(action == "read" for action, _ in actions)
        retired += sum(action == "drain" for action, _ in actions)
    assert read == COUNT
    return peak


def recycled_addresses(plan, events):
    """Use the preceding skip address on each bank and one spare slot."""
    source, sink = banks_of(plan)
    if source != sink:
        return None
    prior = {bank: COUNT + bank for bank in set(source)}
    assignment = []
    for i, bank in enumerate(source):
        address = prior[bank]
        assert address != i
        assignment.append(address)
        prior[bank] = i
    cells = {i: ("skip", i) for i in range(COUNT)}
    staged = set()
    for actions in events:
        for action, i in actions:
            if action == "read":
                assert cells.pop(i) == ("skip", i)
                assert i not in staged
                staged.add(i)
            elif action == "write":
                staged.remove(i)
                address = assignment[i]
                assert address not in cells
                cells[address] = "output", i
            else:
                assert cells.pop(assignment[i]) == ("output", i)
    assert not staged and len(cells) == (0 if plan["drains"] else COUNT)
    return dict(addressed_bytes=(COUNT + len(prior)) * WORD, assignment=assignment)


def smallest_same_deadline_budget(plan, deadline):
    lower, upper = COUNT, 2 * COUNT
    while lower + 1 < upper:
        middle = (lower + upper) // 2
        trial = search(plan, middle)
        if trial["feasible"] and trial["ticks"] <= deadline:
            upper = middle
        else:
            lower = middle
    accepted = search(plan, upper)
    rejected = search(plan, lower)
    assert accepted["ticks"] == deadline
    assert not rejected["feasible"] or rejected["ticks"] > deadline
    return upper


def compare(plan):
    old = search(plan)
    assert old["feasible"] == plan["feasible"]
    if old["feasible"]:
        assert old["ticks"] == plan["ticks"]
        assert old["events"] == [[(kind, index) for kind, index in spans] for spans in plan["events"]]
    tasks, values = dependencies(plan)
    attached = anchor_memory(tasks, values)
    relative = max(attached.values())
    first_drains = {k: v for k, v in attached.items() if k.startswith("drain-") and int(k.split("-")[1]) % PANELS == 0}
    assert relative >= (COUNT + 1) * WORD
    evidence = {}
    for limit in LIMITS:
        trial = search(plan, limit)
        feasible = trial["feasible"]
        measured = count_word_lifetimes(trial["events"], plan["interval"]) if feasible else None
        assert not feasible or relative <= limit * WORD and measured <= limit
        evidence[limit] = dict(ticks=trial.get("ticks"), live_words=measured)
    capacity = (COUNT + 1) * WORD
    endpoints = (old["ticks"] - 1, old["ticks"], old["ticks"] + 16) if old["feasible"] else (54, 70)
    forecasts = []
    for deadline in endpoints:
        check = screen(tasks, values, capacity, deadline + 2)
        assert not old["feasible"] or deadline < old["ticks"] or not any(
            x in check["reject"] for x in ("chain", "port")
        )
        in_limit = evidence[COUNT + 1]["ticks"]
        assert not in_limit or in_limit > deadline or not check["reject"]
        forecasts.append(dict(deadline=deadline, absolute=check["peak"], veto=check["reject"]))
    return dict(plan={key: plan[key] for key in FIELDS},
                original_ticks=old.get("ticks"), exact=evidence,
                own_deadline_live_words=smallest_same_deadline_budget(plan, old["ticks"]) if old["feasible"] else None,
                relative=relative, first_drains=first_drains, forecasts=forecasts,
                recycled=recycled_addresses(plan, old["events"]) if old["feasible"] else None,
                addressed_bytes=sum(old["per_bank_bytes"]) if old["feasible"] else None,
                staged_bytes=old.get("pending_vector_bytes"))


def run():
    content = PARENT.read_bytes()
    archived = json.loads(content)
    candidates = []
    for plan in archived["plans"]:
        same_stream = plan["input_striping"] == plan["output_striping"] == "stream" and plan["output_phase"] == 0
        reverse = plan["input_striping"] == plan["output_striping"] == "stream" and plan["output_phase"] == 1
        same_bank = plan["banks"] == 1
        if plan["stages"] == 2 and (same_stream or reverse or same_bank):
            candidates.append(compare(plan))
    assert len(candidates) == 40
    return dict(parent_sha256=sha256(content).hexdigest(), slot_bytes=WORD, plans=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
