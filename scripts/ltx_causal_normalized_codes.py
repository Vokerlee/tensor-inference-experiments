"""Verify panel-causal codes when a checked LTX RMS receiver recomputes energy."""

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from itertools import product
import json
from math import isqrt
from pathlib import Path
from statistics import median

from ltx_rms_prefix import LEVELS, PROTOCOL as CAPTURE_PROTOCOL, loaded, nearest
from receiver_ray_quantization import block_optimum, decode_dyadic
from learned_column_observer_inputs import ROOT


PROTOCOL = ROOT / "data/ltx-causal-normalized-codes-20261216/protocol.json"


def moment(x, q, grid):
    return tuple(grid*t for t in (sum(v*v for v in x), sum(v*v for v in q),
                                  sum(a*b for a, b in zip(x, q, strict=True))))


def fixed_codes(values, levels, grid_bits):
    peak = max(values)
    target = levels[-1] >> 9
    header = ((peak+target-1)//target-1).bit_length() if peak else grid_bits
    unit = 1 << (header-9)
    table = [unit*x for x in levels]
    return [nearest(table, v) for v in values]


def fit4(values, limit, significand):
    codes, gain = block_optimum(values, [1]*len(values), limit)
    gain = decode_dyadic(gain, significand)
    # Keep the common reference lattice and use a shift-only dyadic decode.
    assert gain.denominator == 1
    return [gain.numerator*z for z in codes]


def norm_fitted4(values, limit, significand):
    codes, gain = block_optimum(values, [1]*len(values), limit)
    if not any(codes):
        return [0]*len(values), [0]*len(values)
    source_energy = sum(x*x for x in values)
    code_energy = sum(c*c for c in codes)
    floor = isqrt(source_energy//code_energy)
    unit = 1 << max(0, floor.bit_length()-significand)
    base = floor//unit
    boundary = code_energy*((2*base+1)*unit)**2
    decoded_gain = (base+(4*source_energy > boundary or
                         (4*source_energy == boundary and base % 2 == 1)))*unit
    gain = decode_dyadic(gain, significand)
    assert gain.denominator == 1
    return [gain.numerator*z for z in codes], [decoded_gain*z for z in codes]


def combined(u, v):
    return tuple(a+b for a, b in zip(u, v, strict=True))


def original_energy(moments, epsilon, k):
    a, b, c = moments
    return k*k*(a+b-2*c) <= a+epsilon


def visible(moments, epsilon, k):
    """Compare the real normalized difference with 1/k without radicals."""
    x, q, cross = moments
    a, b = x+epsilon, q+epsilon
    lhs = k*k*(x*b+q*a)-a*b
    return lhs <= 0 or (cross >= 0 and lhs*lhs <= 4*k**4*cross*cross*a*b)


def polynomial(moments, epsilon, k):
    x, q, cross = moments
    a, b, c = x+epsilon, q+epsilon, cross+epsilon
    left = 4*k**4
    right = (2*k*k-1)**2
    return left-right, 2*left*c-right*(a+b), left*c*c-right*a*b


def chord_at(moments, epsilon, k, tail):
    a, b, c = moments
    if c+epsilon+tail < 0:
        return False
    p, q, r = polynomial(moments, epsilon, k)
    return p*tail*tail+q*tail+r >= 0


def safe_suffix(moments, epsilon, k, lower=0):
    """Certify every exact suffix with energy at least lower."""
    if moments[2]+epsilon+lower < 0:
        return False
    a, b, c = polynomial(moments, epsilon, k)
    shifted_b = b+2*a*lower
    shifted_c = c+b*lower+a*lower*lower
    return shifted_c >= 0 and (shifted_b >= 0 or 4*a*shifted_c >= shifted_b*shifted_b)


def controls():
    # A pure gain can pass before an equal suffix arrives and fail afterwards.
    gain = (10000, 40000, 20000)
    assert chord_at(gain, 1, 16, 0)
    assert not chord_at(gain, 1, 16, 20000)
    assert not safe_suffix(gain, 1, 16)
    assert visible(gain, 1, 16) and not visible(combined(gain, (20000,)*3), 1, 16)
    count = 0
    for x, q, regularizer, k in product(range(1, 15), range(1, 15), (1, 2, 8), (2, 8, 32)):
        triple = (x*x, q*q, x*q)
        p, b, c = polynomial(triple, regularizer, k)
        for lower in (0, 3, 10):
            # Exact minimization at the rational vertex or left endpoint.
            point_num = max(2*p*lower, -b)
            point_den = 2*p
            minimum = p*point_num**2 + b*point_num*point_den + c*point_den**2
            assert safe_suffix(triple, regularizer, k, lower) == (minimum >= 0)
            for tail in (lower, lower+1, lower+11):
                full = combined(triple, (tail,)*3)
                fa, fb, fc = full
                with localcontext() as context:
                    context.prec = 70
                    aj, bj = Decimal(fa+regularizer), Decimal(fb+regularizer)
                    rms2 = Decimal(fa)/aj+Decimal(fb)/bj-2*Decimal(fc)/(aj*bj).sqrt()
                    target = Decimal(1)/(k*k)
                    if abs(rms2-target) > Decimal("1e-60"):
                        assert visible(full, regularizer, k) == (rms2 <= target)
                if safe_suffix(triple, regularizer, k, lower):
                    assert visible(full, regularizer, k)
            count += 1
    return count


def select_panel(table, exact_tail, epsilon, k, width, policy):
    state = (0, 0, 0)
    selection = []
    for index, panel in enumerate(table):
        epsilon_share = epsilon*(index+1)//(len(table)+1)
        for code, choice in enumerate(panel):
            proposed = combined(state, choice)
            if policy == "original":
                accepted = original_energy(proposed, epsilon_share, k)
            elif policy in ("robust", "lookahead"):
                next_energy = 0
                if policy == "lookahead":
                    next_energy = table[index+1][-1][0] if index+1 < len(table) else exact_tail
                accepted = safe_suffix(proposed, epsilon, k, next_energy)
            else:
                accepted = chord_at(proposed, epsilon, k, 0)
            if accepted or code == len(panel)-1:
                selection.append(code)
                state = proposed
                if policy in ("robust", "lookahead"):
                    assert accepted
                break
    total = combined(state, (exact_tail,)*3)
    return total, sum(width[j] for j in selection), selection


def offline(table, exact_tail, epsilon, k, width):
    """Find a minimum-byte complete vector under the augmented chord contract."""
    best_cost = len(table)*width[-1]
    best = [len(width)-1]*len(table)
    original = sum(panel[0][0] for panel in table)
    for choices in product(range(len(width)), repeat=len(table)):
        cost = sum(width[j] for j in choices)
        if cost >= best_cost:
            continue
        q = cross = 0
        for panel, code in zip(table, choices, strict=True):
            _, b, c = panel[code]
            q += b
            cross += c
        if chord_at((original, q, cross), epsilon, k, exact_tail):
            best_cost, best = cost, choices
    return best_cost, list(best)


def run(cfg, spec):
    panel = spec["panel"]
    grid = spec["epsilon_denominator"]
    epsilon = spec["channels"] << (2*spec["grid_bits"])
    by_cut, samples, witnesses = {}, [], {}
    visits = controls()
    for path, meta in spec["archives"].items():
        for region, site, exact, x in loaded(meta, path, spec["grid_bits"]):
            assert len(x) == spec["channels"]
            widths = (panel//2+1, panel+1, panel*exact)
            fitted_widths = (panel//2+cfg["fitted_scale_bytes"], *widths[1:])
            exact_tail = grid*sum(v*v for v in x[-panel:])
            panels = [x[start:start+panel] for start in range(0, len(x)-panel, panel)]
            fixed = [[moment(p, fixed_codes(p, levels, spec["grid_bits"]), grid)
                      for levels in LEVELS]+[moment(p, p, grid)] for p in panels]
            paired = [norm_fitted4(p, cfg["int4_limit"], cfg["scale_significand_bits"]) for p in panels]
            fitted = [[moment(p, pair[0], grid), row[1], row[2]]
                      for p, pair, row in zip(panels, paired, fixed, strict=True)]
            norm_fit = [[moment(p, pair[1], grid), row[1], row[2]]
                        for p, pair, row in zip(panels, paired, fixed, strict=True)]
            source = dict(resolution=meta["resolution"], call=meta["call"], region=region, site=site)
            collect = {}
            all_int4 = {}
            if meta["call"] == cfg["shared_search_call"]:
                shared = fit4(x[:-panel], cfg["int4_limit"], cfg["scale_significand_bits"])
                all_int4["all_int4_shared"] = (moment(x, shared+x[-panel:], grid),
                                              panel//2*len(panels)+cfg["fitted_scale_bytes"])
                all_int4["all_int4_fitted"] = (
                    combined(tuple(sum(p[0][j] for p in fitted) for j in range(3)), (exact_tail,)*3),
                    fitted_widths[0]*len(panels))
            for k in cfg["tolerance_denominators"]:
                methods = (("original", "original", fixed, widths), ("zero_tail", "zero_tail", fixed, widths),
                           ("robust_fixed", "robust", fixed, widths),
                           ("robust_fitted", "robust", fitted, fitted_widths),
                           ("robust_norm_fit", "robust", norm_fit, fitted_widths),
                           ("lookahead_fitted", "lookahead", fitted, fitted_widths))
                for name, policy, table, prices in methods:
                    final, cost, selection = select_panel(table, exact_tail, epsilon, k, prices, policy)
                    result = visible(final, epsilon, k)
                    if policy == "original":
                        assert original_energy(final, epsilon, k)
                    if policy in ("robust", "lookahead"):
                        assert chord_at(final, epsilon, k, 0) and result
                    if not result:
                        witnesses.setdefault(f"{meta['call']}/{k}/{name}", dict(
                            source, moments=final, epsilon=epsilon, selection=selection))
                    collect[f"{k}/{name}"] = dict(bytes=cost, options=selection, passes_recomputed=result)
                for name, table, prices in (("oracle_fixed", fixed, widths),
                                            ("oracle_fitted", fitted, fitted_widths)):
                    cost, selection = offline(table, exact_tail, epsilon, k, prices)
                    collect[f"{k}/{name}"] = dict(bytes=cost, options=selection, passes_recomputed=True)
                    assert cost <= collect[f"{k}/robust_{name.rsplit('_', 1)[1]}"]["bytes"]
                for name, (final, cost) in all_int4.items():
                    collect[f"{k}/{name}"] = dict(bytes=cost, passes_recomputed=visible(final, epsilon, k))
            samples.append(dict(source, modes=collect))
            cut = "traced_call_zero" if meta["call"] == 0 else "other_captured_calls"
            for name, row in collect.items():
                by_cut.setdefault(cut, {}).setdefault(name, []).append(row)
    summaries = {cut: {name: dict(rows=len(rows), passes=sum(row["passes_recomputed"] for row in rows),
                                  median_bytes=median(row["bytes"] for row in rows),
                                  max_bytes=max(row["bytes"] for row in rows))
                        for name, rows in modes.items()} for cut, modes in by_cut.items()}
    return dict(control_checks=visits, results=summaries, rows=samples, witnesses=witnesses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    result = run(json.loads(PROTOCOL.read_bytes()), json.loads(CAPTURE_PROTOCOL.read_bytes()))
    target.mkdir(parents=True, exist_ok=True)
    rows = result.pop("rows")
    (target/"summary.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    with (target/"rows.jsonl").open("w") as stream:
        for row in rows:
            print(json.dumps(row, separators=(",", ":"), sort_keys=True), file=stream)
    print(json.dumps(result["results"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
