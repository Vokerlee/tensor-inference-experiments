"""Price an independent exact reader on the same captured PV transport menu."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from attention_native_coalescing import block_domains
from attention_value_certificate import PROTOCOL, ROOT, heads
from compare_attention_key_mean_mass import profiles
from compare_attention_mass_oracles import block_data, verify
from compare_attention_prefix_mass import DENOMINATOR, WIDTH, add
from compare_attention_window_packets import WINDOW, windows


ARCHIVE = ROOT / "reports/statistics/2026-12-20-attention-window-packets/result.json"
CONTRACTS = ("pv_only", "window_mass", "even_blocks", "arbitrary_full", "late_even_or_odd")
WIDE_BYTES = 256


@dataclass(frozen=True)
class Option:
    mask: tuple
    vectors: tuple
    transport: int
    narrow_positions: int


def price(choice, contract, window, mass_bytes):
    if contract == "window_mass":
        return choice.bytes + (mass_bytes if any(choice.mask) else 0)
    if contract == "even_blocks":
        exact = sum(use and i % 2 == 0 for i, use in enumerate(choice.mask, start=window * WINDOW))
    elif contract in ("arbitrary_full", "late_even_or_odd"):
        exact = sum(choice.mask)
    else:
        exact = 0
    return choice.bytes + WIDE_BYTES * exact


def combined(menus, contract, masses):
    choices = []
    for window, group in enumerate(zip(*menus, strict=True)):
        options = [Option(entries[0].mask, tuple(item.vector for item in entries),
                          sum(price(item, contract, window, masses[row][window])
                              for row, item in enumerate(entries)), sum(item.low for item in entries))
                   for entries in zip(*group, strict=True)]
        choices.append(sorted(options, key=lambda x: (x.transport, -x.narrow_positions, x.mask)))
    return choices


def transition(state, option, cap):
    after = tuple(add(row, error) for row, error in zip(state, option.vectors, strict=True))
    return after if all(max(row) <= bound for row, bound in zip(after, cap, strict=True)) else None


def choose(menu, caps, exhaustive):
    initial = tuple((0,) * len(vector) for vector in menu[0][0].vectors)
    state = initial
    chosen = []
    for group, cap in zip(menu, caps, strict=True):
        for option in group:
            after = transition(state, option, cap)
            if after is not None:
                chosen.append(option)
                state = after
                break
        else:
            raise AssertionError("no safe option")
    best = tuple(chosen)
    cost_bound = sum(option.transport for option in best)
    if exhaustive:
        remaining = [0] * (len(menu) + 1)
        for i in range(len(menu) - 1, -1, -1):
            remaining[i] = remaining[i + 1] + menu[i][0].transport

        def search(i, cost, error, path):
            nonlocal best, cost_bound
            if cost + remaining[i] >= cost_bound:
                return
            if i == len(menu):
                best, cost_bound = path, cost
                return
            for option in menu[i]:
                new_cost = cost + option.transport
                if new_cost + remaining[i + 1] >= cost_bound:
                    break
                after = transition(error, option, caps[i])
                if after is not None:
                    search(i + 1, new_cost, after, (*path, option))

        search(0, 0, initial, ())

    return dict(bytes=cost_bound, mask=tuple(use for option in best for use in option.mask))


def exact_mass(p):
    masses = []
    for start in range(0, len(p), WINDOW * WIDTH):
        subtotal = sum(p[start:start + WINDOW * WIDTH])
        # Each head has a common public exponent in the dyadic replay.
        # Reserve a 32-bit aligned slot of the smallest sufficient width.
        width = 4 * max(1, (subtotal.bit_length() + 31) // 32)
        assert int.from_bytes(subtotal.to_bytes(width, "little"), "little") == subtotal
        masses.append(width)
    return masses


def replay_head(head, probabilities, values, exponent, prior):
    vmax = max(max(map(abs, row)) for row in values)
    data = [tuple(block_data(p, values)) for p in probabilities]
    menus = []
    row_caps = []
    for p, blocks in zip(probabilities, data, strict=True):
        sizes, masses, _, _ = zip(*blocks)
        scales, _, _ = block_domains(p, exponent, [4]*len(blocks), WIDTH, "nearest", "e4m3fn")
        menus.append(list(windows(blocks, scales)))
        budgets, _ = profiles(p, sizes, masses)
        row_caps.append([mass * vmax // DENOMINATOR if i % WINDOW == WINDOW - 1 or i == len(blocks) - 1 else None
                         for i, mass in enumerate(budgets["prefix"])])
    caps = [tuple(x) for x in zip(*(tuple(cap for cap in row if cap is not None) for row in row_caps), strict=True)]
    metadata = [exact_mass(p) for p in probabilities]
    wide = WIDE_BYTES * sum(len(blocks) for blocks in data)
    result = {}
    for contract in CONTRACTS:
        common = choose(combined(menus, contract, metadata), caps, exhaustive=True)
        causal = []
        lower = []
        for i, row in enumerate(menus):
            prepared = combined([row], contract, [metadata[i]])
            available = [(cap[i],) for cap in caps]
            online = choose(prepared, available, exhaustive=False)
            best = choose(prepared, available, exhaustive=True)
            for pick in (common, online, best):
                verify(probabilities[i], values, vmax, data[i], pick["mask"], row_caps[i])
            if contract == "pv_only":
                old = prior[tuple(head), i]["record"]["prefix"]
                assert online["bytes"] == old["packets"]["transfer_bytes"]
                assert best["bytes"] == old["oracle"]["transfer_bytes"]
            causal.append(online)
            lower.append(best)
        total = sum(v["bytes"] for v in lower)
        assert total <= sum(v["bytes"] for v in causal) <= wide
        assert total <= common["bytes"] <= wide
        if contract in ("arbitrary_full", "late_even_or_odd"):
            # A narrow block needs its literal FP32 companion when either
            # possible late contract can ask for it. No lossless codec.
            assert total == wide
        result[contract] = dict(common=common, causal=causal, oracle=lower, wide=wide)
    return dict(head=head, contracts=result, summary_bytes=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = {(tuple(row["head"]), row["query"]): row for row in json.loads(ARCHIVE.read_bytes())}
    selected = [replay_head(head, p, v, ep, prior) for head, p, v, ep, _ in heads(json.loads(PROTOCOL.read_bytes()))]
    summary = {}
    for contract in CONTRACTS:
        choices = [item["contracts"][contract] for item in selected]
        summary[contract] = dict(wide=sum(r["wide"] for r in choices),
                                 common=sum(r["common"]["bytes"] for r in choices),
                                 causal=sum(p["bytes"] for r in choices for p in r["causal"]),
                                 oracle=sum(p["bytes"] for r in choices for p in r["oracle"]))
    print(json.dumps(summary))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(status="complete", summary=summary, heads=selected),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
