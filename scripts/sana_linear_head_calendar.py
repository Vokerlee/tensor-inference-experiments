"""Price head packs and the quotient receiver of SANA's second attention GEMM."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import Calendar, PRIORITIES
from residual_layer_placement import ceil_div, groups as strips
import sana_linear_head_quality
from sana_linear_head_quality import CHANNELS, quantify, verify_packing


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "reports" / "statistics" / "2026-12-20-sana-native-receiver" / "transformer-config.json"
QUERY_TILE = 64
PHYSICAL_N = 128
LANES = 128
OPERANDS = 2 * 1024**2
RESULTS = 2 * 1024**2
PROFILES = ((32, 128, 256), (256, 256, 256), (256, 1024, 1024))


def make_layouts(heads):
    def full(head):
        return [(head, j) for j in range(CHANNELS + 1)]

    single = [full(h) for h in range(heads)]
    triple = [[col for h in range(a, b) for col in full(h)] for a, b in strips(heads, 3)]

    split = []
    for a, b in strips(heads, 7):
        if b - a == 7:
            shared = full(b - 1)
            split.append([col for h in range(a, a + 3) for col in full(h)] + shared[:16])
            split.append([col for h in range(a + 3, b - 1) for col in full(h)] + shared[16:])
        else:
            for first, last in strips(b - a, 3):
                split.append([col for h in range(a + first, a + last) for col in full(h)])

    flattened = [col for h in range(heads) for col in full(h)]
    fp8 = [flattened[a:b] for a, b in strips(len(flattened), PHYSICAL_N)]
    separate = [[(h, j) for h in range(a, b) for j in range(1, CHANNELS + 1)]
                for a, b in strips(heads, 4)]
    return (
        ("bf16_single", single, 128, False),
        ("bf16_triple", triple, 128, False),
        ("bf16_split", split, 128, False),
        ("fp8_dense", fp8, 256, False),
        ("bf16_vector_denominator", separate, 128, True),
    )


def split_heads(ordered, number, owners):
    inputs = sorted({head for head, col in ordered if col and owners.get(head, number) != number})
    return inputs


def calendar(layout, tokens, rates, dedicated, preformatted=False, observer=False, restore=None, summaries=False):
    name, ordered_groups, physical_k, separate = layout
    element_bytes = 1 if physical_k == 256 else 2
    physical_rhs = physical_k * PHYSICAL_N * element_bytes
    backing_rate, return_rate, rhs_rate = rates
    cal = Calendar(backing_rate, return_rate, rhs_rate)
    cal.rates.update(argument=256, denominator=1)
    owners = {h: g for g, cols in enumerate(ordered_groups) for h, j in cols if j == 0}
    cross = [split_heads(cols, g, owners) for g, cols in enumerate(ordered_groups)]
    needs_later = {(owners[h], h) for heads in cross for h in heads}
    stored_denoms = {}
    scale_ready = {}
    if element_bytes == 1 and not preformatted:
        for head in owners:
            elements = CHANNELS * (CHANNELS + 1)
            raw = cal.add("dma", 4 * elements, "whole_head_for_scale")
            scale_ready[head] = cal.add("vector", 0, "score_head_scale", raw,
                                        ticks=ceil_div(elements * (3 if restore else 1), LANES)
                                        + (ceil_div(CHANNELS, 32) if restore else 0))
    last_matrix = None
    last_result = [None, None]
    last_query = [None, None]
    for g, cols in enumerate(ordered_groups):
        active_heads = sorted({head for head, _ in cols})
        present = len(active_heads)
        assert present * CHANNELS <= physical_k and len(cols) <= PHYSICAL_N
        score_elements = CHANNELS * (len(cols) + (present if separate else 0))
        logical_score_bytes = (
            score_elements * element_bytes + (2 * present if element_bytes == 1 else 0)
            if preformatted else 4 * score_elements
        )
        center_bytes = 4 * sum(j != 0 for _, j in cols) + 2 * present if restore else 0
        weights = cal.add("dma", logical_score_bytes + (center_bytes if preformatted else 0),
                          "logical_scores", last_matrix)
        scales = [scale_ready[h] for h in active_heads] if scale_ready else []
        coded = cal.add("vector", 0, "score_pack", weights, *scales,
                        ticks=ceil_div(score_elements * (5 if observer else 2 if restore and not preformatted else 1), LANES)
                        + (ceil_div(len(cols), 32) if observer else 0))
        block = cal.add("argument", physical_rhs, "dense_score_packet", coded)
        last_matrix = cal.add("matrix", physical_rhs, "score_program", block, last_matrix)
        outgoing = [h for h, j in cols if j == 0 and (g, h) in needs_later]
        for tile, (start, stop) in enumerate(strips(tokens, QUERY_TILE)):
            count = stop - start
            slot = tile % 2
            logical_q_bytes = present * CHANNELS * 2
            if preformatted and element_bytes == 1:
                logical_q_bytes = present * (CHANNELS + 2)
            evidence_bytes = 0
            if restore and observer and preformatted:
                evidence_bytes = present * (6 if summaries else CHANNELS * 2)
            q_bytes = count * (logical_q_bytes + evidence_bytes)
            q_raw = cal.add("dma", q_bytes, "logical_query", last_query[slot], last_result[slot])
            q_pack = cal.add("vector", 0, "query_pack", q_raw,
                             ticks=count * ceil_div(present * CHANNELS, LANES) * (
                                 3 if element_bytes == 1 and not preformatted else 1 + observer
                             ))
            lhs = cal.add("argument", count * physical_k * element_bytes, "query_packet", q_pack)
            denominators = []
            if separate:
                read = cal.add("argument", q_bytes, "separate_query_read", q_raw)
                duration = count + 5 if dedicated else count * (ceil_div(present * CHANNELS, LANES) + 5)
                den = cal.add("denominator" if dedicated else "vector", 0, "denominator_dot", read,
                              ticks=duration)
                denominators.append(den)
            else:
                den = None
                if cross[g]:
                    sources = [stored_denoms[h, start] for h in cross[g]]
                    denominators.append(cal.add("result", 4 * count * len(sources), "continued_denominator", *sources))
            last_matrix = cal.add("matrix", count * physical_k * element_bytes, "issue", last_matrix, lhs,
                                  last_result[slot], ticks=count)
            last_query[slot] = cal.join(last_matrix, den)
            returned = cal.add("result", count * PHYSICAL_N * 4, "fp32_return", last_matrix)
            store = None
            if outgoing:
                store = cal.add("result", 4 * count * len(outgoing), "retained_denominator", returned)
                stored_denoms.update({(h, start): store for h in outgoing})
            numerator = sum(j != 0 for _, j in cols)
            divided = cal.add("vector", 0, "quotient", returned, *denominators,
                              ticks=count * (ceil_div(numerator, 32) + (element_bytes == 1)
                                             + (2 * ceil_div(numerator, LANES) if restore == "explicit" else 0)))
            output = cal.add("result", 2 * count * numerator, "output", divided)
            last_result[slot] = cal.join(output, store)
            cal.add("vector", 0, "row_ready", output, ticks=0)

    lhs_bytes = tokens * physical_k * element_bytes
    assert cal.bytes["issue"] == cal.bytes["query_packet"] == len(ordered_groups) * lhs_bytes
    assert cal.bytes["retained_denominator"] == cal.bytes["continued_denominator"]
    # Grant two physical query/return tiles and one cached denominator image
    # per head that actually splits. Original scores already exist at the cut.
    denominator_bytes = len({head for group in cross for head in group}) * tokens * 4
    argument_bytes = physical_rhs + 2 * QUERY_TILE * (physical_k * element_bytes + physical_k * 2)
    result_bytes = 2 * QUERY_TILE * PHYSICAL_N * 6 + denominator_bytes + (PHYSICAL_N * 4 if restore else 0)
    assert argument_bytes <= OPERANDS and result_bytes <= RESULTS
    best = min((cal.simulate(p) for p in PRIORITIES), key=lambda row: (row["finish"], row["policy"]))
    return dict(name=name, dedicated_denominator=dedicated, preformatted=preformatted, observer=observer, restore=restore,
                summaries=summaries, groups=len(ordered_groups), k=physical_k,
                argument_bytes=argument_bytes, result_bytes=result_bytes,
                bytes=dict(cal.bytes), **best)


def run():
    config_bytes = CONFIG.read_bytes()
    config = json.loads(config_bytes)
    heads = config["num_attention_heads"]
    assert (heads, config["attention_head_dim"]) == (36, CHANNELS)
    heads_layouts = make_layouts(heads)
    packed_checks = verify_packing(heads_layouts, heads)
    # Any unsplit set occupies at most three heads per packet. Ten BF16
    # packets imply at least six split heads and at least 42 occurrences,
    # above the 40 head occurrences allowed by K128.
    assert 10 * (128 // CHANNELS) < heads + (heads - 10 * (128 // (CHANNELS + 1)))
    assert [len(row[1]) for row in heads_layouts] == [36, 12, 11, 10, 9]
    parent = json.loads(CONFIG.with_name("result.json").read_bytes())
    assert parent["config_sha256"] == sha256(config_bytes).hexdigest()
    tokens = parent["geometry"]["rows"]
    assert tokens == 1024
    profiles = []
    for rates in PROFILES:
        rows = [calendar(layout, tokens, rates, False) for layout in heads_layouts]
        rows.append(calendar(heads_layouts[-1], tokens, rates, True))
        rows.extend(calendar(layout, tokens, rates, False, preformatted=True)
                    for layout in heads_layouts[1:4])
        rows.append(calendar(heads_layouts[3], tokens, rates, False, preformatted=True, observer=True))
        profiles.append(dict(rates=rates, rows=rows))
    return dict(status="complete", config_sha256=sha256(config_bytes).hexdigest(),
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                quality_sha256=sha256(Path(sana_linear_head_quality.__file__).read_bytes()).hexdigest(),
                packed_checks=packed_checks, vector_fp32_dot_floor=ceil_div(heads * tokens * CHANNELS * (CHANNELS + 1), LANES),
                profiles=profiles, quality=quantify())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for profile in output["profiles"]:
        print(profile["rates"], [(row["name"], row["dedicated_denominator"], row["preformatted"], row["finish"])
                                 for row in profile["rows"]])


if __name__ == "__main__":
    main()
