"""Price compact exact late-reader state beside a certified packed P/V path."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from attention_value_certificate import PROTOCOL, ROOT, heads
from compare_attention_mass_calendar import LANES, ceil_ratio, check_direct, initial, learned_case
from compare_attention_prefix_mass import WIDTH
from compare_attention_window_packets import WINDOW
from graph_route_decision import Contract, Witness


ARCHIVE = ROOT / "reports/statistics/2026-12-20-attention-mass-calendar/result.json"
WORD = 8
LINE = 32
WIDE = 256
SLOTS = 2


@dataclass(frozen=True)
class Plan:
    location: str
    early: int
    late: int
    overlap_bytes: int
    transport: int


def aligned(size):
    return LINE * ceil_ratio(size, LINE)


def exact_state(probability, family):
    pieces = tuple(tuple(probability[i:i + WIDTH]) for i in range(0, len(probability), WIDTH))
    block = tuple(map(sum, pieces))
    if family == "block":
        values = block
    else:
        values = (sum(block[::2]), sum(block[1::2]))
    if max(values).bit_length() > 8 * WORD:
        return None
    stored = b"".join(v.to_bytes(WORD, "little") for v in values)
    restored = tuple(int.from_bytes(stored[i:i + WORD], "little") for i in range(0, len(stored), WORD))
    assert restored == values
    if family == "parity":
        assert restored == tuple(sum(v for i, v in enumerate(probability) if (i // WIDTH) % 2 == side)
                                 for side in (0, 1))
    else:
        assert sum(restored) == sum(probability)
    return aligned(len(stored))


def front(case, mask, port, passes, location, *, copy_even=False):
    state = initial(case["blocks"], SLOTS)
    producer, link, matrix = state.producer, state.link, state.matrix
    sender, receiver = list(state.sender), list(state.receiver)
    summary = retained_ready = 0
    traffic = 0
    for i, menu in enumerate(case["menu"]):
        slot = i % SLOTS
        choice = menu[tuple(mask[i * WINDOW:(i + 1) * WINDOW])]
        blocks = len(choice.mask)
        lanes = WIDTH * blocks
        output = max(producer, sender[slot]) + ceil_ratio(lanes, LANES)
        if location == "source":
            output += passes * ceil_ratio(lanes, LANES)
        output += ceil_ratio(WIDTH * sum(choice.mask), LANES)
        link = max(link, output, receiver[slot]) + ceil_ratio(choice.bytes, port)
        traffic += choice.bytes
        matrix = max(matrix, link, retained_ready) + blocks
        if location == "destination":
            assert not any(mask)
            summary = max(link, summary, retained_ready) + passes * ceil_ratio(lanes, LANES)
        if copy_even:
            even = sum((i * WINDOW + j) % 2 == 0 for j in range(blocks))
            assert all(not use for j, use in enumerate(choice.mask) if (i * WINDOW + j) % 2 == 0)
            retained_ready = max(matrix, summary) + ceil_ratio(2 * even * WIDE, 128)
        producer = output
        sender[slot] = link
        receiver[slot] = max(matrix, summary, retained_ready)
    return matrix, producer, link, summary, traffic, retained_ready


def plans(case, mask, family, port, stage, delay, passes, *, known_even=False, copy_even=False):
    bits = len(mask)
    literal_bytes = bits * WIDE
    wide = (False,) * bits
    raw_early, _, _, _, raw_traffic, _ = front(case, wide, port, passes, "raw")
    reveal = raw_early + delay
    # Raw supports the selected function after scanning the original support.
    # For a K64 request there is one block. The larger parity is the hard case.
    count = 1 if family == "block" else ceil_ratio(bits, 2)
    raw_late = reveal + ceil_ratio(count * WIDTH, LANES)
    raw = Plan("raw", raw_early, raw_late, literal_bytes, raw_traffic)
    exact_bytes = exact_state(case["p"], family)
    if stage == "literals" or exact_bytes is None:
        return raw, ()

    early, producer, link, _, traffic, retained = front(case, mask, port, passes, "source", copy_even=copy_even)
    even_bytes = ceil_ratio(bits, 2) * WIDE if known_even else 0
    # Keep one exact statistic at each side while forwarding a copy.
    forward_end = max(producer, link) + ceil_ratio(exact_bytes, port)
    local = Plan("held_source", early, max(retained, max(reveal, producer, link) + 1 + ceil_ratio(LINE, port)),
                 even_bytes + exact_bytes, traffic + LINE)
    forwarded = Plan("forwarded", early, max(retained, max(reveal, forward_end) + 1),
                     even_bytes + 2 * exact_bytes, traffic + exact_bytes)
    dst_early, _, _, dst_ready, dst_traffic, dst_retained = front(
        case, wide, port, passes, "destination", copy_even=copy_even)
    destination = Plan("wide_destination", dst_early, max(dst_retained, max(reveal, dst_ready) + 1),
                       even_bytes + exact_bytes, dst_traffic)
    return raw, (local, forwarded, destination)


def first_collision(case, mask):
    position = 0
    for use, block in zip(mask, case["data"], strict=True):
        size, _, _, errors = block
        if use:
            p = case["p"][position:position + size]
            decoded = [v + e for v, e in zip(p, errors, strict=True)]
            seen = {}
            for lane, (value, code) in enumerate(zip(p, decoded, strict=True)):
                prior = seen.setdefault(code, (lane, value))
                if prior[1] != value:
                    other, original = prior
                    swapped = p.copy()
                    swapped[other], swapped[lane] = value, original
                    assert sum(p) == sum(swapped) and decoded[other] == decoded[lane]
                    return dict(block=position // WIDTH, lanes=[other, lane],
                                original=[original, value], swapped=[value, original],
                                retained_code=code, preserved_block_mass=sum(p))
        position += size
    return None


def measure(cases, masks, port, passes, family, *, known_even=False, copy_even=False):
    whole = []
    for case in cases:
        for mask in masks:
            check_direct(case, mask)
        raw, _ = plans(case, masks[0], family, port, "literals", 8, passes)
        base = Witness(("literal",), {"late": raw.overlap_bytes}, {"early": raw.early, "final": raw.late},
                       0, raw.transport)
        rows = [base]
        for index, mask in enumerate(masks):
            _, choices = plans(case, mask, family, port, "functional", 8, passes,
                               known_even=known_even, copy_even=copy_even)
            for summary in choices:
                rows.append(Witness((summary.location, index), {"late": summary.overlap_bytes},
                                    {"early": summary.early, "final": summary.late}, 0, summary.transport))
        whole.append((base, rows))
    # A common placement and mask must work for all four queries.
    names = set.intersection(*(set(w.identity for w in rows) for _, rows in whole))
    solutions = {}
    small = 128 + (ceil_ratio(cases[0]["blocks"], 2) * WIDE if known_even else 0)
    for cap in (small, max(w.peak["late"] for w, _ in whole)):
        matching = []
        for name in sorted(names):
            candidates = [next(w for w in rows if w.identity == name) for _, rows in whole]
            if any(not choice.resource_eligible(Contract({"late": cap}, {}, 0))
                   or choice.outputs["early"] > raw.outputs["early"]
                   or choice.outputs["final"] > raw.outputs["final"]
                   for choice, (raw, _) in zip(candidates, whole, strict=True)):
                continue
            matching.append(dict(plan=name, peak=max(w.peak["late"] for w in candidates),
                                 outputs=[w.outputs for w in candidates],
                                 traffic=sum(w.bytes for w in candidates)))
        def timing(row):
            return sum(w["final"] for w in row["outputs"]), sum(w["early"] for w in row["outputs"]), row["traffic"]
        solutions[cap] = dict(
            min_state=min(matching, key=lambda x: (x["peak"], timing(x)), default=None),
            min_time=min(matching, key=timing, default=None),
            best_wide=min((row for row in matching if row["plan"][0] == "literal" or row["plan"][1] == 0),
                          key=timing, default=None),
        )
    return dict(port=port, passes=passes, family=family,
                raw=[asdict(w) for w, _ in whole], solutions=solutions)


def run():
    archive = json.loads(ARCHIVE.read_bytes())["heads"]
    previous = {tuple(row["head"]): row for row in archive}
    records = []
    for head, probabilities, values, exponent, _ in heads(json.loads(PROTOCOL.read_bytes())):
        cases = [learned_case(row, values, exponent) for row in probabilities]
        modes = []
        collision = None
        for port in (32, 128):
            old = next(p for p in previous[tuple(head)]["profiles"] if p["profile"] == [port, 2, False])
            raw_mask = (False,) * cases[0]["blocks"]
            masks = tuple(dict.fromkeys((raw_mask, tuple(old["static"]["mask"]),
                                         tuple(old["static_realized"]["mask"]))))
            for mask in masks:
                if collision is None:
                    collision = next((w for case in cases if (w := first_collision(case, mask)) is not None), None)
            for passes in (1, 4):
                for family in ("parity", "block"):
                    modes.append(measure(cases, masks, port, passes, family))
        records.append(dict(head=head, collision=collision, modes=modes))
        print(head, "proven exact-family choices",
              sum(m["solutions"][128]["min_state"] is not None for m in modes), flush=True)
    return records


def certified_collision(case, mask):
    position = 0
    for use, block in zip(mask, case["data"], strict=True):
        size, _, _, errors = block
        if use:
            p = case["p"][position:position + size]
            decoded = [v + e for v, e in zip(p, errors, strict=True)]
            seen = {}
            for lane, (value, code) in enumerate(zip(p, decoded, strict=True)):
                prior = seen.setdefault(code, (lane, value))
                if prior[1] == value:
                    continue
                other, original = prior
                swapped = p.copy()
                swapped[other], swapped[lane] = value, original
                changed = list(case["data"])
                changed[position // WIDTH] = (*block[:3], [q - x for q, x in zip(decoded, swapped, strict=True)])
                candidate = dict(case, data=changed)
                try:
                    check_direct(candidate, mask)
                except AssertionError:
                    continue
                assert sum(p) == sum(swapped)
                return dict(block=position // WIDTH, lanes=[other, lane], original=[original, value],
                            swapped=[value, original], same_decoded_value=code)
        position += size
    return None


def combined(*, physical=False):
    previous = {tuple(row["head"]): row for row in json.loads(ARCHIVE.read_bytes())["heads"]}
    records = []
    for head, probabilities, values, exponent, _ in heads(json.loads(PROTOCOL.read_bytes())):
        cases = [learned_case(row, values, exponent) for row in probabilities]
        full = (False,) * cases[0]["blocks"]
        example = None
        modes = []
        for port in (32, 128):
            old = next(p for p in previous[tuple(head)]["profiles"] if p["profile"] == [port, 2, False])
            frozen = (tuple(old["static"]["mask"]), tuple(old["static_realized"]["mask"]))
            if example is None:
                for mask in frozen:
                    for case in cases:
                        check_direct(case, mask)
                        example = certified_collision(case, mask)
                        if example:
                            break
                    if example:
                        break
            restricted = tuple(dict.fromkeys((full, *(tuple(use and i % 2 == 1 for i, use in enumerate(mask))
                                                      for mask in frozen))))
            legal = []
            for mask in restricted:
                try:
                    for case in cases:
                        check_direct(case, mask)
                except AssertionError:
                    # Removing narrow choices can also remove cancellation.
                    continue
                legal.append(mask)
            even_raw = ceil_ratio(len(full), 2) * WIDE
            candidates = measure(cases, legal, port, 1, "parity")
            # The known even reader uses wide blocks already in the transport.
            # Add their exact resident addresses to both summary placements
            # and compare with the all-raw layout in the same footprint.
            mode = dict(port=port, legal_masks=len(legal), required_even=even_raw,
                        unknown_literal=len(full) * WIDE, summary_only=candidates["solutions"][128])
            if mode["summary_only"]["min_state"]:
                mode["joint_peak"] = mode["required_even"] + mode["summary_only"]["min_state"]["peak"]
                assert all(choice[::2] == full[::2] for choice in legal)
            if physical:
                mode["physical"] = {
                    "direct_landing": measure(cases, legal, port, 1, "parity", known_even=True)
                    ["solutions"][even_raw + 128],
                    "copy": measure(cases, legal, port, 1, "parity", known_even=True, copy_even=True)
                    ["solutions"][even_raw + 128],
                }
            modes.append(mode)
        records.append(dict(head=head, collision=example, modes=modes))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--physical", action="store_true")
    args = parser.parse_args()
    result = combined(physical=args.physical) if args.joint else run()
    args.output.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
