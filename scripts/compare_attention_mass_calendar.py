"""Price attention window masks through QK, normalization, transport and PV."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from attention_native_coalescing import block_domains
from attention_value_certificate import PROTOCOL, ROOT, heads
from compare_attention_key_mean_mass import profiles
from compare_attention_mass_oracles import block_data, verify
from compare_attention_prefix_mass import DENOMINATOR, WIDTH, add
from compare_attention_receiver_contract import exact_mass
from compare_attention_window_packets import WINDOW, windows


PARENT = ROOT / "reports/statistics/2026-12-20-attention-receiver-contract/result.json"
LANES = 128
PROFILES = (
    (32, 1, False), (32, 2, False),
    (128, 1, False), (128, 2, False),
    (256, 2, False), (128, 2, True),
)
OBSERVERS = (0, 1, 2)
PACKET = 256
VALUE_BYTES_PER_BLOCK = WIDTH * 64 * 2


def ceil_ratio(value, divisor):
    return (value + divisor - 1) // divisor


@dataclass(frozen=True)
class State:
    producer: int
    link: int
    matrix: int
    mass: int
    sender: tuple
    receiver: tuple

    @property
    def finish(self):
        return max(self.matrix, self.mass)


def initial(blocks, slots):
    qk = ceil_ratio(blocks, 2)
    reduction = qk + ceil_ratio(2 * WIDTH * blocks, LANES)
    return State(reduction, 0, qk, 0, (0,) * slots, (0,) * slots)


def advance(state, choice, mass_bytes, port, value_backing, slot, observer_passes, control_ticks=0):
    blocks = len(choice.mask)
    count_narrow = sum(choice.mask)
    output = max(state.producer, state.sender[slot])
    output += ceil_ratio(WIDTH * blocks, LANES)  # emit normalized FP32 probabilities
    output += ceil_ratio(WIDTH * blocks * observer_passes, LANES) + control_ticks
    output += ceil_ratio(WIDTH * count_narrow, LANES)  # pack chosen narrow runs
    send_mass = bool(count_narrow)
    payload = choice.bytes + (mass_bytes if send_mass else 0)
    # Backed V and P use the same path and destination reservation in this profile.
    transfer = max(output, state.link, state.receiver[slot])
    transfer += ceil_ratio(payload, port)
    sender_release = transfer
    if value_backing:
        transfer += ceil_ratio(VALUE_BYTES_PER_BLOCK * blocks, port)
    product = max(transfer, state.matrix) + blocks  # common logical K64 issues
    summary = max(transfer, state.mass) + (0 if send_mass else ceil_ratio(WIDTH * blocks, LANES))
    assert summary <= product
    sender = (*state.sender[:slot], sender_release, *state.sender[slot + 1:])
    receiver = (*state.receiver[:slot], max(product, summary), *state.receiver[slot + 1:])
    return State(output, transfer, product, summary, sender, receiver)


def score(case, mask, profile, observer):
    port, slots, backing = profile
    state = initial(len(mask), slots)
    for i, group in enumerate(case["menu"]):
        choice = group[tuple(mask[i * WINDOW:(i + 1) * WINDOW])]
        state = advance(state, choice, case["mass"][i], port, backing, i % slots, observer)
    return state.finish


def path_options(cases, index):
    return zip(*(c["menu"][index].values() for c in cases), strict=True)


def choose(cases, profile, old_masks, observer, *, exhaustive):
    port, slots, backing = profile
    blocks = cases[0]["blocks"]
    # The byte-trained masks provide a feasible incumbent. Literal wide is
    # always legal and lets the compiler avoid the observer altogether.
    candidates = [dict(mask=tuple(mask), ticks=[score(c, mask, profile, observer) for c in cases])
                  for mask in old_masks]
    best = min(candidates, key=lambda a: sum(a["ticks"]))
    visits = 0

    def search(index, state, errors, path):
        nonlocal best, visits
        visits += 1
        if index == len(cases[0]["menu"]):
            ticks = [s.finish for s in state]
            if sum(ticks) < sum(best["ticks"]):
                best = dict(mask=path, ticks=ticks)
            return

        steps = []
        for group in path_options(cases, index):
            numeric = tuple(add(e, item.vector) for e, item in zip(errors, group, strict=True))
            if any(max(e) > c["caps"][index] for e, c in zip(numeric, cases, strict=True)):
                continue
            new = tuple(advance(s, item, c["mass"][index], port, backing, index % slots, observer)
                        for s, item, c in zip(state, group, cases, strict=True))
            remaining = blocks - min(blocks, (index + 1) * WINDOW)
            # Even perfect overlap cannot retire the remaining common matrix issues,
            # or physical packets on the same link, in less than these service floors.
            side = ceil_ratio(remaining, WINDOW) * ceil_ratio(PACKET, port)
            if backing:
                side += ceil_ratio(VALUE_BYTES_PER_BLOCK * remaining, port)
            lower = sum(max(s.finish, s.matrix + remaining, s.link + side) for s in new)
            steps.append((lower, new, numeric, group[0].mask))
        steps.sort(key=lambda t: (t[0], t[3]))
        for lower, new, numeric, mask in steps if exhaustive else steps[:1]:
            if lower < sum(best["ticks"]):
                search(index + 1, new, numeric, (*path, *mask))

    if exhaustive:
        state = tuple(initial(blocks, slots) for _ in cases)
        errors = tuple((0,) * len(next(iter(c["menu"][0].values())).vector) for c in cases)
        search(0, state, errors, ())
    return dict(**best, visited=visits)


def learned_case(p, values, exponent):
    data = tuple(block_data(p, values))
    widths, masses, _, _ = zip(*data)
    scales, _, _ = block_domains(p, exponent, [4] * len(data), WIDTH, "nearest", "e4m3fn")
    vmax = max(max(map(abs, row)) for row in values)
    budget, _ = profiles(p, widths, masses)
    expanded = tuple(m * vmax // DENOMINATOR if i % WINDOW == WINDOW - 1 or i == len(data) - 1 else None
                     for i, m in enumerate(budget["prefix"]))
    return dict(blocks=len(data), menu=[{item.mask: item for item in group} for group in windows(data, scales)],
                caps=tuple(x for x in expanded if x is not None), expanded=expanded,
                data=data, p=p, values=values, vmax=vmax, mass=exact_mass(p))


def range_vectors(case, groups):
    """Enclose all downstream columns in a group with one signed interval."""
    data = case["data"]
    if groups == 0:
        return [(sum(map(abs, block[3])) * case["vmax"],) for block in data]
    width = len(case["values"][0])
    assert width % groups == 0
    size = width // groups
    vectors = []
    for i, block in enumerate(data):
        error = block[3]
        left = i * WIDTH
        values = case["values"][left:left + len(error)]
        positive = sum(max(value, 0) for value in error)
        negative = positive - sum(error)
        ranges = [(min(x[j] for x in values for j in range(start, start + size)),
                   max(x[j] for x in values for j in range(start, start + size)))
                  for start in range(0, width, size)]
        vectors.append(tuple(high * positive - low * negative for low, high in ranges)
                       + tuple(high * negative - low * positive for low, high in ranges))
    return vectors


def reduced_causal(case, profile, groups, passes, vectors):
    port, slots, backing = profile
    state = initial(case["blocks"], slots)
    error = (0,) * len(vectors[0])
    mask = ()
    # One control tick per window for a parallel comparison of its <=16 masks.
    for i, menu in enumerate(case["menu"]):
        steps = []
        for choice in menu.values():
            window = vectors[i * WINDOW:(i + 1) * WINDOW]
            delta = [v for narrow, v in zip(choice.mask, window, strict=True) if narrow]
            after = tuple(value + sum(d[k] for d in delta) for k, value in enumerate(error))
            if max(after) > case["caps"][i]:
                continue
            next_state = advance(state, choice, case["mass"][i], port, backing, i % slots, passes, control_ticks=1)
            steps.append((next_state.finish, choice.bytes, -choice.low, choice.mask, next_state, after))
        _, _, _, picked, state, error = min(steps, key=lambda x: x[:4])
        mask += picked
    return dict(mask=mask, ticks=state.finish, groups=groups, passes=passes)


def exact_vectors(case):
    values = case["values"]
    result = []
    position = 0
    for size, _, _, errors in case["data"]:
        positive = tuple(sum(e*v for e, v in zip(errors, col, strict=True))
                         for col in zip(*values[position:position + size], strict=True))
        result.append((*positive, *(-v for v in positive)))
        position += size
    return result


def exact_case(case):
    vectors = exact_vectors(case)
    menu = []
    for i, group in enumerate(case["menu"]):
        window = vectors[i*WINDOW:(i+1)*WINDOW]
        row = {}
        for mask, item in group.items():
            selected = [vector for vector, narrow in zip(window, mask, strict=True) if narrow]
            vector = tuple(sum(v[j] for v in selected) for j in range(len(window[0])))
            row[mask] = type(item)(mask, item.low, item.narrow, item.wide, vector)
        menu.append(row)
    return dict(**{**case, "menu": menu})


def check_direct(case, mask):
    """Validate the selected reduced certificate by reconstructing the product."""
    values = case["values"]
    result = (0,) * len(values[0])
    position = 0
    for i, block in enumerate(case["data"]):
        size, _, _, errors = block
        if mask[i]:
            piece = tuple(sum(e*v for e, v in zip(errors, col, strict=True))
                          for col in zip(*values[position:position + size], strict=True))
            result = add(result, piece)
        position += size
        if case["expanded"][i] is not None:
            assert max(map(abs, result)) <= case["expanded"][i]


def check(case, mask):
    verify(case["p"], case["values"], case["vmax"], case["data"], mask, case["expanded"])


def packed(cases, realized, profile, ancestor):
    blocks = cases[0]["blocks"]
    raw = (False,) * blocks
    old_static = tuple(ancestor["common"]["mask"])
    assert all(c["blocks"] == blocks for c in cases)

    def transfer_bytes(case, mask):
        return sum(choice.bytes + (case["mass"][i] if any(choice.mask) else 0)
                   for i, group in enumerate(case["menu"])
                   for choice in (group[tuple(mask[i * WINDOW:(i + 1) * WINDOW])],))

    assert sum(transfer_bytes(c, old_static) for c in cases) == ancestor["common"]["bytes"]
    for key in ("causal", "oracle"):
        assert all(transfer_bytes(c, record["mask"]) == record["bytes"]
                   for c, record in zip(cases, ancestor[key], strict=True))
    static = choose(cases, profile, (raw, old_static), 0, exhaustive=True)
    hindsight = choose(realized, profile, (raw, static["mask"]), 0, exhaustive=True)
    literal = choose(cases, profile, (raw,), 0, exhaustive=False)
    result = []
    for i, case in enumerate(cases):
        check(case, static["mask"])
        causal = tuple(ancestor["causal"][i]["mask"])
        old_oracle = tuple(ancestor["oracle"][i]["mask"])
        candidates = (static["mask"], causal, old_oracle, raw)
        check_direct(case, hindsight["mask"])
        row = dict(fixed=static["ticks"][i], fixed_realized=hindsight["ticks"][i], wide=literal["ticks"][i])
        for cost in OBSERVERS:
            optimistic = choose([case], profile, candidates, cost, exhaustive=True)
            fixed_causal = choose([case], profile, (causal,), cost, exhaustive=False)
            check(case, optimistic["mask"])
            check(case, fixed_causal["mask"])
            row[str(cost)] = dict(oracle=optimistic, prior_causal=fixed_causal)
        row["reduced"] = {}
        for groups in (0, 4):
            vectors = range_vectors(case, groups)
            for passes in (1, 2):
                reduced = reduced_causal(case, profile, groups, passes, vectors)
                check_direct(case, reduced["mask"])
                row["reduced"][f"{groups}/{passes}"] = reduced
        result.append(row)
    port, slots, backing = profile
    # Reserve maximum slots even on all-wide. This is a conservative provision
    # from complete FP32 QK scores, sender windows, and destination windows.
    reservations = dict(scores=blocks * PACKET, sender=slots * (WINDOW * PACKET + 4 * WINDOW + 8),
                        receiver=slots * (WINDOW * PACKET + 4 * WINDOW + 8
                                         + (WINDOW * VALUE_BYTES_PER_BLOCK if backing else 0)))
    return dict(profile=profile, static=static, static_realized=hindsight, rows=result, reservations=reservations)


def run(archive, protocol):
    result = []
    previous = {tuple(h["head"]): h["contracts"]["window_mass"] for h in archive["heads"]}
    for head, p, v, ep, _ in heads(protocol):
        cases = [learned_case(row, v, ep) for row in p]
        realized = [exact_case(c) for c in cases]
        observed = [packed(cases, realized, profile, previous[tuple(head)]) for profile in PROFILES]
        print(head, [sum(r["fixed"] for r in p["rows"]) for p in observed], flush=True)
        result.append(dict(head=head, profiles=observed))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = PARENT.read_bytes()
    protocol = PROTOCOL.read_bytes()
    result = run(json.loads(prior), json.loads(protocol))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(parent_sha256=sha256(prior).hexdigest(),
                                           protocol_sha256=sha256(protocol).hexdigest(), heads=result),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
