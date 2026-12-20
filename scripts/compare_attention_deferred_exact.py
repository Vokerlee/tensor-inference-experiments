"""Price a deferred exact request with a sender reservation and a shared link."""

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


PRIOR = ROOT / "reports/statistics/2026-12-20-attention-receiver-contract/result.json"
PACKET = 256
SOURCE_CAPS = (0, 2, 4, 8, 16)
REQUEST_TICKS = (0, 1)
LEADS = (0, 2, 4, 8)


@dataclass(frozen=True)
class Traffic:
    mask: tuple
    front_bytes: int
    even: int
    odd: int


def inventory(path):
    mask = tuple(use for group in path for use in group.mask)
    even = sum(mask[::2])
    odd = sum(mask[1::2])
    return Traffic(mask, sum(group.bytes for group in path), even, odd)


def fixed(mask, menu):
    selected = [next(x for x in group if x.mask == tuple(mask[i*WINDOW:(i+1)*WINDOW]))
                for i, group in enumerate(menu)]
    return inventory(selected)


def exact_menu(menu, caps, wide_packets):
    """Keep the least first-phase traffic for each pair of late counts."""
    best = {}
    floor = [0] * (len(menu) + 1)
    for i in range(len(menu) - 1, -1, -1):
        floor[i] = floor[i + 1] + min(choice.bytes for choice in menu[i])
    initial = (0,) * len(menu[0][0].vector)

    def visit(i, bytes_used, total, selected):
        if bytes_used + floor[i] > wide_packets * PACKET:
            return
        if i == len(menu):
            item = inventory(selected)
            key = item.even, item.odd
            if key not in best or item.front_bytes < best[key].front_bytes:
                best[key] = item
            return
        for choice in menu[i]:
            after = add(total, choice.vector)
            if max(after) <= caps[i]:
                visit(i + 1, bytes_used + choice.bytes, after, (*selected, choice))

    visit(0, 0, initial, ())
    return tuple(best.values())


def deadline_frontier(inventories, wide_ticks):
    """Exact Pareto inputs for one nonpreemptive two-phase link."""
    best = {}
    for item in inventories:
        for even in range(item.even + 1):
            for odd in range(item.odd + 1):
                copy_now = item.even + item.odd - even - odd
                front = (item.front_bytes + PACKET - 1) // PACKET + copy_now
                held = even + odd
                tail = max(even, odd)
                if front + tail > wide_ticks:
                    continue
                key = held, tail
                row = dict(mask=item.mask, front=front, retained=held,
                           eager=(item.even - even, item.odd - odd), reread=(even, odd))
                if key not in best or front < best[key]["front"]:
                    best[key] = row
    return tuple(best.values())


def predictions(frontier, wide):
    rows = []
    for cap in SOURCE_CAPS:
        for request in REQUEST_TICKS:
            for lead in LEADS:
                reveal = max(0, wide - lead)

                def finish(row):
                    # A quota selects exact copies before the cut. The
                    # unresolved support can trigger only one of the tails.
                    later = max(row["reread"])
                    return max(reveal, row["front"]) + (later + request if later else 0)

                winners = [row for row in frontier if row["retained"] <= cap]
                choice = min(winners, key=lambda row: (finish(row), row["retained"], row["front"]))
                elapsed = finish(choice)
                tail = max(choice["reread"])
                row = dict(cap=cap, request=request, lead=lead, reveal=reveal, wide=wide,
                           finish=elapsed, witness=choice)
                if elapsed < wide:
                    row["latest_strict_reveal"] = wide - (tail + request if tail else 0) - 1
                rows.append(row)
    return rows


def minimum_transport_gate():
    # For k narrow blocks and h<=k retained blocks, ideal first service
    # is W-h+ceil(k/4)+1 or greater. One late request and the larger
    # parity tail cost at least ceil(h/2)+1 more ticks.
    for retained in range(1, 18):
        optimistic = (retained + 3) // 4 - retained // 2 + 2
        if optimistic < 0:
            return dict(minimum_retained_blocks=retained, minimum_lead=(retained + 1) // 2 + 2)
    raise AssertionError("no strict win in the captured geometry")


def held_transfer(template, menu, caps, p, values, vmax, data):
    if template["finish"] == template["wide"]:
        return dict(eligible=False, feasible=True, gain=0)
    mask = template["witness"]["mask"]
    state = (0,) * len(menu[0][0].vector)
    for i, group in enumerate(menu):
        piece = next(choice for choice in group if choice.mask == mask[i*WINDOW:(i+1)*WINDOW])
        state = add(state, piece.vector)
        limit = caps[min((i + 1) * WINDOW, len(data)) - 1]
        if max(state) > limit:
            return dict(eligible=True, feasible=False, failed_window=i, gain=0)
    verify(p, values, vmax, data, mask, caps)
    item = fixed(mask, menu)
    retained = template["witness"]["reread"]
    early = item.even + item.odd - sum(retained)
    front = (item.front_bytes + PACKET - 1) // PACKET + early
    finish = max(front, template["reveal"]) + max(retained) + template["request"]
    return dict(eligible=True, feasible=True, front=front, finish=finish, gain=template["wide"] - finish)


def replay(head, probabilities, values, exponent, prior):
    rows = []
    template = None
    vmax = max(max(map(abs, row)) for row in values)
    for query, p in enumerate(probabilities):
        data = tuple(block_data(p, values))
        widths, masses, _, _ = zip(*data)
        scales, _, _ = block_domains(p, exponent, [4]*len(data), WIDTH, "nearest", "e4m3fn")
        menu = list(windows(data, scales))
        limits, _ = profiles(p, widths, masses)
        caps = [mass * vmax // DENOMINATOR if i % WINDOW == WINDOW - 1 or i == len(data) - 1 else None
                for i, mass in enumerate(limits["prefix"])]
        raw = Traffic((False,) * len(data), PACKET * len(data), 0, 0)
        data_from_prior = prior["contracts"]["pv_only"]
        causal = fixed(data_from_prior["causal"][query]["mask"], menu)
        common = fixed(data_from_prior["common"]["mask"], menu)
        assert causal.front_bytes == data_from_prior["causal"][query]["bytes"]
        timed = {"fixed_common": (raw, common), "prior_causal": (raw, causal)}
        if query == 0:
            timed["per_row_oracle"] = exact_menu(menu, [cap for cap in caps if cap is not None], len(data))
        variants = {}
        for label, candidates in timed.items():
            frontier = deadline_frontier(candidates, len(data))
            results = predictions(frontier, len(data))
            for mask in {row["witness"]["mask"] for row in results}:
                verify(p, values, vmax, data, mask, caps)
            assert all(row["finish"] == len(data) for row in results if row["lead"] == 0 or row["cap"] == 0)
            variants[label] = results
        if query == 0:
            template = next(row for row in variants["per_row_oracle"]
                            if (row["cap"], row["request"], row["lead"]) == (16, 1, 8))
            transfer = None
        else:
            transfer = held_transfer(template, menu, caps, p, values, vmax, data)
        rows.append(dict(head=head, query=query, wide=len(data), variants=variants, held_transfer=transfer))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = {tuple(row["head"]): row for row in json.loads(PRIOR.read_bytes())["heads"]}
    rows = [row for head, p, v, ep, _ in heads(json.loads(PROTOCOL.read_bytes()))
            for row in replay(head, p, v, ep, prior[tuple(head)])]
    assert len(rows) == 48
    summary = []
    for variant in ("fixed_common", "prior_causal", "per_row_oracle"):
        for cap in SOURCE_CAPS:
            for request in REQUEST_TICKS:
                for lead in LEADS:
                    cases = [option for row in rows for option in row["variants"].get(variant, ())
                             if (option["cap"], option["request"], option["lead"]) == (cap, request, lead)]
                    margin = [x["wide"] - x["finish"] for x in cases]
                    summary.append(dict(variant=variant, cap=cap, request=request, lead=lead,
                                        tested=len(cases), wins=sum(x > 0 for x in margin),
                                        saved_ticks=sum(margin),
                                        max_sender_bytes=PACKET * max(x["witness"]["retained"] for x in cases)))
    gate = minimum_transport_gate()
    for row in rows:
        for option in (p for results in row["variants"].values() for p in results):
            if option["request"] == 1 and option["finish"] < option["wide"]:
                assert option["lead"] >= gate["minimum_lead"]
                assert option["witness"]["retained"] >= gate["minimum_retained_blocks"]
    transfers = [row["held_transfer"] for row in rows if row["held_transfer"] and row["held_transfer"]["eligible"]]
    print(json.dumps(dict(gate=gate, eligible=len(transfers), certified=sum(r["feasible"] for r in transfers),
                          faster=sum(r["gain"] > 0 for r in transfers))))
    print(json.dumps([row for row in summary if row["lead"] == 4 and row["request"] == 1
                      and row["cap"] in (4, 8, 16)]))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(status="complete", transport_gate=gate, summary=summary, rows=rows),
                                      separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
