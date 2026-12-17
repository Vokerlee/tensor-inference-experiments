"""Charge reference probes and one projected residual before a wide deadline."""

from itertools import product

from learned_gemm_causal_scales import K, LANES, WORD, bank_reads
from paired_prefix_service import observer, service


def product_trace(shared, timing, rate, count, conditioned, scalar):
    """Use one product station and charge a final Gram and guard phase."""
    _, arrivals = bank_reads(shared)
    row_shift = max(arrivals)
    tail = arrivals[-(K // WORD):]
    available = timing["prefix_end"]
    encoded = max(tail) + row_shift + 3
    jobs = []
    if conditioned:
        jobs.extend((tick + row_shift, 3 * WORD) for tick in tail)
    if count:
        jobs.extend((tick + shift, WORD * count) for tick, shift in product(tail, (0, row_shift)))
    jobs.append((encoded, 3 * K + (2 * K if scalar else 0)))
    # Source moments are independent of prefix outputs. Gram reductions
    # consume the calculated probe and prefix values once available.
    work = (3 * LANES if conditioned else 0) + (9 * count if conditioned else 3 * count) + (3 if scalar else 0)
    end = max(available + 1, observer(jobs, rate)) + -(-work // rate) + 1
    return dict(ready=end, products=sum(products for _, products in jobs) + work, final_products=work)


def nominal(shared, tick, rate, slack):
    timing = service(2, shared, tick, rate, slack)
    profiles = {
        "baseline": product_trace(shared, timing, rate, 0, True, False),
        "probe16": product_trace(shared, timing, rate, 16, False, False),
        "menu16": product_trace(shared, timing, rate, 16, True, False),
        "rank_baseline": product_trace(shared, timing, rate, 0, True, True),
        "rank_menu16": product_trace(shared, timing, rate, 16, True, True),
    }
    assert profiles["menu16"]["products"] >= profiles["probe16"]["products"]
    assert profiles["rank_baseline"]["products"] > profiles["baseline"]["products"]
    assert profiles["rank_menu16"]["ready"] >= profiles["menu16"]["ready"]
    return dict(wide=timing["wide_end"], narrow=timing["narrow_end"], deadline=timing["decision_deadline"],
                prefix_end=timing["prefix_end"], profiles=profiles)


def key(row):
    return row["left"], row["right"], row["pairing"]


def study(learned, projected):
    charged = []
    by_pair = {key(row): row for row in projected["rows"]}
    assert len(by_pair) == len(learned["pairs"])
    for shared, tick, rate, extra in product((False, True), (1, 4), (128, 512, 2048), (0, 8, 24)):
        timing = nominal(shared, tick, rate, extra)
        profiles = timing["profiles"]
        rows = []
        for record in learned["pairs"]:
            projections = by_pair[key(record)]["results"]
            for first, second in zip(record["decisions"], projections, strict=True):
                assert (first["sector"], first["divisor"]) == (second["sector"], second["divisor"])
                admitted = {key: first["methods"][key] for key in ("baseline", "probe16", "menu16")}
                admitted.update({f"rank_{key}": second["modes"][key] for key in ("baseline", "menu16")})
                assert first["methods"]["truth"] == second["truth"]
                assert all(not value or second["truth"] for value in admitted.values())
                use = {key: safe and profiles[key]["ready"] <= timing["deadline"]
                       and timing["narrow"] < timing["wide"] for key, safe in admitted.items()}
                rows.append(dict(pair=key(record), sector=first["sector"], divisor=first["divisor"],
                                 admitted=admitted, use=use))
        assert len(rows) == 432
        charged.append(dict(shared_bank=shared, issue_ticks=tick, observer_products_per_tick=rate,
                            extra_window=extra, timing=timing, rows=rows))
    assert len(charged) == 36
    return charged
