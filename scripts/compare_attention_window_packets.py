"""Audit signed-window masks against exact scale-aware LHS packet costs."""

from dataclasses import dataclass
from itertools import product
import json

from attention_native_coalescing import block_domains, intersection
from attention_value_certificate import PROTOCOL, heads
from compare_attention_key_mean_mass import profiles
from compare_attention_mass_oracles import block_data, verify
from compare_attention_prefix_mass import DENOMINATOR, WIDTH, add


WINDOW = 4


@dataclass(frozen=True)
class Choice:
    mask: tuple
    low: int
    narrow: int
    wide: int
    vector: tuple

    @property
    def packets(self):
        return self.narrow + self.wide

    @property
    def bytes(self):
        return 256 * self.packets + 4 * self.narrow


def packets(mask, domains):
    narrow = wide = 0
    open_domain = None
    for use, domain in zip(mask, domains, strict=True):
        if not use:
            wide += 1
            open_domain = None
            continue
        overlap = None if open_domain is None else intersection([open_domain, domain])
        if overlap is None:
            narrow += 1
            open_domain = domain
        else:
            open_domain = overlap
    return narrow, wide


def windows(data, domains):
    for start in range(0, len(data), WINDOW):
        blocks = data[start:start + WINDOW]
        scales = domains[start:start + WINDOW]
        width = len(blocks[0][2])
        yield [
            Choice(mask, sum(block[0] for block, use in zip(blocks, mask, strict=True) if use),
                   *packets(mask, scales),
                   tuple(sum(block[2][j] for block, use in zip(blocks, mask, strict=True) if use)
                         for j in range(width)))
            for mask in product((False, True), repeat=len(blocks))
        ]


def metrics(schedule):
    return dict(
        mask=tuple(use for choice in schedule for use in choice.mask),
        narrow_positions=sum(choice.low for choice in schedule),
        packets=sum(choice.packets for choice in schedule),
        narrow_packets=sum(choice.narrow for choice in schedule),
        transfer_bytes=sum(choice.bytes for choice in schedule),
    )


def greedy(menu, caps, *, objective):
    state = (0,) * len(menu[0][0].vector)
    selected = []
    for group, cap in zip(menu, caps, strict=True):
        candidates = [choice for choice in group if max(add(state, choice.vector)) <= cap]
        assert candidates
        if objective == "positions":
            winner = min(candidates, key=lambda a: (-a.low, a.bytes, a.mask))
        else:
            winner = min(candidates, key=lambda a: (a.bytes, -a.low, a.mask))
        selected.append(winner)
        state = add(state, winner.vector)
    return selected


def optimum(menu, caps):
    best = greedy(menu, caps, objective="packets")
    best_bytes = sum(a.bytes for a in best)
    suffix = [0] * (len(menu) + 1)
    for i in range(len(menu) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + min(a.bytes for a in menu[i])
    ordered = [sorted(group, key=lambda a: (a.bytes, -a.low)) for group in menu]

    def visit(i, cost, state, selected):
        nonlocal best_bytes, best
        if cost + suffix[i] >= best_bytes:
            return
        if i == len(menu):
            best_bytes = cost
            best = selected
            return
        for choice in ordered[i]:
            after = add(state, choice.vector)
            if max(after) <= caps[i]:
                visit(i + 1, cost + choice.bytes, after, (*selected, choice))

    visit(0, 0, (0,) * len(menu[0][0].vector), ())
    return best


def main():
    rows = []
    for head, probabilities, values, exponent, _ in heads(json.loads(PROTOCOL.read_text())):
        vmax = max(max(map(abs, row)) for row in values)
        for query, p in enumerate(probabilities):
            data = tuple(block_data(p, values))
            sizes, masses, _, _ = zip(*data)
            scales, _, _ = block_domains(p, exponent, [4]*len(data), WIDTH, "nearest", "e4m3fn")
            menu = list(windows(data, scales))
            budgets, _ = profiles(p, sizes, masses)
            record = {}
            for name in ("prefix", "grouped"):
                caps = [mass * vmax // DENOMINATOR if i % WINDOW == WINDOW - 1 or i == len(data) - 1 else None
                        for i, mass in enumerate(budgets[name])]
                compact_caps = [cap for cap in caps if cap is not None]
                position = greedy(menu, compact_caps, objective="positions")
                packet = greedy(menu, compact_caps, objective="packets")
                oracle = optimum(menu, compact_caps)
                # Full enumeration of two windows verifies the search on
                # a small instance, including each physical packing cost.
                tiny = min(2, len(menu))
                trials = product(*menu[:tiny])
                def valid(path):
                    state = (0,) * len(menu[0][0].vector)
                    for choice, cap in zip(path, compact_caps[:tiny], strict=True):
                        state = add(state, choice.vector)
                        if max(state) > cap:
                            return False
                    return True
                exact = min(sum(choice.bytes for choice in path) for path in trials if valid(path))
                assert exact == sum(a.bytes for a in optimum(menu[:tiny], compact_caps[:tiny]))
                results = {label: metrics(plan) for label, plan in (
                    ("positions", position), ("packets", packet), ("oracle", oracle)
                )}
                assert results["oracle"]["transfer_bytes"] <= min(
                    results["positions"]["transfer_bytes"], results["packets"]["transfer_bytes"]
                )
                for outcome in results.values():
                    verify(p, values, vmax, data, outcome["mask"], caps)
                record[name] = results
            assert record["grouped"]["oracle"]["transfer_bytes"] <= record["prefix"]["oracle"]["transfer_bytes"]
            rows.append(dict(head=head, query=query, wide_packets=len(data),
                             live_window_bytes=4*min(WINDOW*WIDTH, len(p)), record=record))
    assert len(rows) == 48
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
