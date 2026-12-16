"""Compare exact and streaming precision allocation across a centered receiver."""

import argparse
from functools import lru_cache
from decimal import Decimal, localcontext
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from math import isqrt
from pathlib import Path
from random import Random
from statistics import median
import struct
from typing import NamedTuple
from zipfile import ZipFile

from ltx_rms_prefix import LEVELS, PROTOCOL as CAPTURE_PROTOCOL, nearest
from partial_gram_contrast import decoded, integer_units, rounded_word
from probe_partial_gram_contrast import inputs
from sana_preparation_cut import read_array


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/centered-moment-allocation-20261216/protocol.json"
NAMES = ("int4", "mean_int4", "fp8", "exact")


class Option(NamedTuple):
    values: tuple
    total: int
    squares: int
    bounds: tuple
    hull: tuple
    size: int


def moments(values):
    return sum(values), sum(v*v for v in values)


def det(o, a, b):
    return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])


def hull(points):
    unique = sorted(set(points))
    if len(unique) < 3:
        return tuple(unique)
    def chain(ordered):
        boundary = []
        for p in ordered:
            while len(boundary) >= 2 and det(boundary[-2], boundary[-1], p) <= 0:
                boundary.pop()
            boundary.append(p)
        return boundary
    return tuple(chain(unique)[:-1] + chain(reversed(unique))[:-1])


def nearest_pow2(values, cap, minimum):
    peak = max(map(abs, values))
    needed = max(1, (peak + cap - 1) // cap)
    step = 1 << max(minimum, (needed - 1).bit_length())
    rounded = []
    for value in values:
        code, residual = divmod(abs(value), step)
        code += 2 * residual > step or (2 * residual == step and code % 2 == 1)
        assert code <= cap
        rounded.append(code*step if value >= 0 else -code*step)
    return tuple(rounded)


def mean_int4(values):
    count = len(values)
    assert count > 0 and count & (count - 1) == 0
    total = sum(values)
    assert total % count == 0
    base = total // count
    payload = nearest_pow2([value - base for value in values], 7, count.bit_length() - 1)
    assert sum(payload) % count == 0
    shift = base - sum(payload) // count
    assert -(1 << 63) <= shift < (1 << 63)
    result = tuple(v + shift for v in payload)
    assert sum(result) == total
    return result


def fp8(values):
    peak = max(map(abs, values))
    menu = LEVELS[1]
    needed = max(1, (peak + (menu[-1] >> 9) - 1) // (menu[-1] >> 9))
    step = 1 << max(0, (needed - 1).bit_length() - 9)
    levels = [step * rung for rung in menu]
    return tuple(nearest(levels, abs(value)) * (1 if value >= 0 else -1) for value in values)


def option(source, values, size):
    delta = [y-x for x, y in zip(source, values, strict=True)]
    return Option(values, *moments(values), (min(delta), max(delta)), hull(zip(source, values, strict=True)), size)


def menus(vector, panel, exact_bytes, mean_header):
    costs = (panel//2 + 1, panel//2 + 1 + mean_header, panel + 1, panel*exact_bytes)
    table = []
    for start in range(0, len(vector) - panel, panel):
        x = tuple(vector[start:start + panel])
        candidates = [nearest_pow2(x, 7, 0), mean_int4(x), fp8(x), x]
        table.append((x, [option(x, values, size) for values, size in zip(candidates, costs, strict=True)]))
    return table, tuple(vector[-panel:]), costs


def good_coordinate(x, y, sx, sy, dx, dy, n, k):
    u, v = n*x-sx, n*y-sy
    right = 2*k*k*u*v
    base = dx*dy
    left = k*k*(u*u*dy+v*v*dx)-base
    if right >= 0:
        return left <= 0 or left*left <= right*right*base
    return left <= 0 and left*left >= right*right*base


def denominator(total, sq, n, epsilon):
    return n*sq-total*total+n*n*epsilon


def check(points, sx, sy, dx, dy, n, k):
    return all(good_coordinate(x, y, sx, sy, dx, dy, n, k) for x, y in points)


def exact_case(table, tail, n, epsilon, k, codes, use_hull):
    sx, qx = moments([value for source, _ in table for value in source] + list(tail))
    sy, sq = moments(tail)
    selected = [options[index] for (_, options), index in zip(table, codes, strict=True)]
    sy += sum(o.total for o in selected)
    sq += sum(o.squares for o in selected)
    dx, dy = denominator(sx, qx, n, epsilon), denominator(sy, sq, n, epsilon)
    if use_hull:
        checks = [o.hull for o in selected] + [hull(zip(tail, tail, strict=True))]
    else:
        checks = [list(zip(source, opt.values, strict=True)) for (source, _), opt in zip(table, selected, strict=True)]
        checks.append(list(zip(tail, tail, strict=True)))
    return all(check(p, sx, sy, dx, dy, n, k) for p in checks)


@lru_cache(maxsize=24)
def order(panel_count, costs, variants):
    return sorted((sum(costs[i] for i in mask), mask) for mask in product(variants, repeat=panel_count))


def oracle(table, tail, n, epsilon, k, costs, variants):
    tail_stats = moments(tail)
    tail_hull = hull(zip(tail, tail, strict=True))
    sx = tail_stats[0] + sum(sum(x) for x, _ in table)
    qx = tail_stats[1] + sum(sum(v*v for v in x) for x, _ in table)
    dx = denominator(sx, qx, n, epsilon)
    choices = order(len(table), costs, variants)
    for number, (price, mask) in enumerate(choices, 1):
        selected = [options[index] for (_, options), index in zip(table, mask, strict=True)]
        sy = tail_stats[0] + sum(o.total for o in selected)
        sq = tail_stats[1] + sum(o.squares for o in selected)
        dy = denominator(sy, sq, n, epsilon)
        if all(check(o.hull, sx, sy, dx, dy, n, k) for o in selected) and check(tail_hull, sx, sy, dx, dy, n, k):
            assert exact_case(table, tail, n, epsilon, k, mask, False)
            return price, mask, number
    raise AssertionError("exact assignment must pass")


def nonnegative(a, b, c):
    return a >= 0 and c >= 0 and b*b <= 4*a*c


def ratio_check(x, q, num, den):
    upper, lower = (den+num)**2, (den-num)**2
    square = den*den
    return (nonnegative(*(square*a-lower*b for a,b in zip(x, q, strict=True)))
            and nonnegative(*(upper*b-square*a for a,b in zip(x, q, strict=True))))


def guard(sx, qx, sy, qy, lo, hi, count, n, epsilon, k, method):
    remaining = n-count
    x = (count*remaining, -2*remaining*sx, denominator(sx, qx, n, epsilon))
    y = (count*remaining, -2*remaining*sy, denominator(sy, qy, n, epsilon))
    drift = sy-sx
    # Include the unseen coordinates whose decoded residuals will be zero.
    raw_error = max(abs(n*min(0,lo)-drift), abs(n*max(0,hi)-drift))
    variance_floor = n*(count*qy-sy*sy) + count*n*n*epsilon
    if sy == sx and qy == qx:
        return k*k*raw_error**2*count <= variance_floor
    norm_max = isqrt(n-1) + int(isqrt(n-1)**2 < n-1)
    for share in (1, 2, 3):
        if (4*k*raw_error)**2 * count > share*share*variance_floor:
            continue
        residual_tolerance = 4-share
        scale_den = 4*k*norm_max
        if method == "prefix_only":
            # Impute an all-zero unseen suffix. This is a deliberately weak control.
            if ratio_check((0,0,x[2]), (0,0,y[2]), residual_tolerance, scale_den):
                return True
        elif ratio_check(x, y, residual_tolerance, scale_den):
            return True
    return False


def causal(table, n, epsilon, k, variants, method="robust"):
    sx = qx = sy = qy = count = lo = hi = cost = 0
    sequence = []
    for source, options in table:
        add_x, add_qx = moments(source)
        sx += add_x
        qx += add_qx
        count += len(source)
        for index in sorted(variants, key=lambda mode: (options[mode].size, mode)):
            opt = options[index]
            lower, upper = min(lo,opt.bounds[0]), max(hi,opt.bounds[1])
            total, squares = sy+opt.total, qy+opt.squares
            if index != 3 and not guard(sx, qx, total, squares, lower, upper, count, n, epsilon, k, method):
                continue
            sy, qy, lo, hi = total, squares, lower, upper
            cost += opt.size
            sequence.append(index)
            break
    assert len(sequence) == len(table)
    return cost, tuple(sequence)



def signed_bytes(value):
    bits = 1 + (value if value >= 0 else ~value).bit_length()
    return (bits + 7) // 8


def known_suffixes(table, tail):
    sx, qx = moments(tail)
    lo, hi = min(tail), max(tail)
    result = []
    for x, _ in reversed(table):
        result.append((sx, qx, lo, hi))
        a, b = moments(x)
        sx, qx = sx + a, qx + b
        lo, hi = min(lo,min(x)), max(hi,max(x))
    return (sx,qx), list(reversed(result))


def informed_summary(dx, dy, raw_error, n, k):
    norm_max = isqrt(n-1) + int(isqrt(n-1)**2 < n-1)
    for share in (1, 2, 3):
        if (4*k*raw_error)**2 <= share*share*dy and ratio_check(
            (0,0,dx), (0,0,dy), 4-share, 4*k*norm_max
        ):
            return True
    return False


def observed(table, tail, n, epsilon, k, modes, method):
    """Diagnostic: source-only summaries of every exact fallback suffix arrive early."""
    (sx,qx), remaining = known_suffixes(table,tail)
    dx = denominator(sx,qx,n,epsilon)
    sy = qy = lo = hi = cost = 0
    choices, history = [], []
    max_hull, suffix_bytes = 0, signed_bytes(sx) + signed_bytes(qx)
    for (_, options), (ts,tq,lq,hq) in zip(table,remaining,strict=True):
        suffix_bytes += sum(map(signed_bytes,(ts,tq,lq,hq)))
        for index in sorted(modes,key=lambda m:(options[m].size,m)):
            opt = options[index]
            new_s, new_q = sy+opt.total, qy+opt.squares
            lower, upper = min(lo,opt.bounds[0]), max(hi,opt.bounds[1])
            dy = denominator(new_s+ts,new_q+tq,n,epsilon)
            if method == "hull":
                panels = [*history,opt.hull,((lq,lq),(hq,hq))]
                passed = all(check(points,sx,new_s+ts,dx,dy,n,k) for points in panels)
                if index == 3:
                    assert passed
            else:
                shift = new_s+ts-sx
                raw_error = max(abs(n*lower-shift),abs(n*upper-shift))
                passed = informed_summary(dx,dy,raw_error,n,k)
            if index != 3 and not passed:
                continue
            sy,qy,lo,hi = new_s,new_q,lower,upper
            cost += opt.size
            choices.append(index)
            if method == "hull":
                history.append(opt.hull)
                max_hull = max(max_hull,sum(signed_bytes(x)+signed_bytes(y) for v in history for x,y in v))
            break
    return cost,tuple(choices),suffix_bytes,max_hull

def controls():
    rng = Random(829)
    checked = 0
    for _ in range(90):
        x = tuple(rng.randrange(-7, 8) * 2 for _ in range(8))
        n, epsilon, panel = len(x), rng.randrange(1, 5), 2
        table, tail, costs = menus(x, panel, 4, 8)
        for k in (2, 4, 8):
            hs = []
            for choice in product(range(4), repeat=len(table)):
                direct = exact_case(table, tail, n, epsilon, k, choice, False)
                assert direct == exact_case(table, tail, n, epsilon, k, choice, True)
                if direct:
                    hs.append((sum(costs[i] for i in choice), choice))
                checked += 1
            assert oracle(table, tail, n, epsilon, k, costs, tuple(range(4)))[:2] == min(hs)
            cost, selected = causal(table, n, epsilon, k, tuple(range(4)))
            assert (cost, selected) >= min(hs) and exact_case(table, tail, n, epsilon, k, selected, False)
            for method in ("summary","hull"):
                result = observed(table,tail,n,epsilon,k,tuple(range(4)),method)
                assert result[:2] >= min(hs) and exact_case(table,tail,n,epsilon,k,result[1],False)
    # The unobserved constant suffix can be the extremum, away from zero.
    a = (4, -8, 10)
    b = (4, 8, 10)
    assert ratio_check((0,0,a[2]), (0,0,b[2]), 1, 8)
    assert not ratio_check(a, b, 1, 8)
    for _ in range(512):
        x,y,sx,sy = [rng.randrange(-32,33) for _ in range(4)]
        dx,dy,k = rng.randrange(1,128),rng.randrange(1,128),rng.choice((2,4,8))
        with localcontext() as decimal:
            decimal.prec = 70
            actual = abs(Decimal(4*x-sx)/Decimal(dx).sqrt()-Decimal(4*y-sy)/Decimal(dy).sqrt())
            limit = Decimal(1)/k
            if abs(actual-limit) > Decimal("1e-60"):
                assert good_coordinate(x,y,sx,sy,dx,dy,4,k) == (actual <= limit)
                checked += 1
    suffix_checks = 0
    for _ in range(128):
        x = tuple(rng.randrange(-128,129) for _ in range(3))
        q = tuple(u+rng.randrange(-1,2) for u in x)
        sx,qx = moments(x)
        sy,qy = moments(q)
        delta = [v-u for u,v in zip(x,q,strict=True)]
        if guard(sx,qx,sy,qy,min(delta),max(delta),3,5,4,4,"robust"):
            for tail in product(range(-24,25,4),repeat=2):
                tx,qt = moments(tail)
                a,b = sx+tx,sy+tx
                dx,dy = denominator(a,qx+qt,5,4),denominator(b,qy+qt,5,4)
                assert check(zip(x+tail,q+tail,strict=True),a,b,dx,dy,5,4)
                suffix_checks += 1
    assert suffix_checks > 0
    checked += suffix_checks
    assert good_coordinate(2, 2, 2, 2, 16, 16, 4, 8)
    assert not good_coordinate(2, -2, 0, 0, 16, 16, 4, 8)
    return checked


def ltx_rows(spec, capture):
    n = capture["channels"]
    for path, meta in capture["archives"].items():
        if meta["call"] != 0:
            continue
        content = (ROOT / path).read_bytes()
        assert len(content) == meta["bytes"] and sha256(content).hexdigest() == meta["sha256"]
        with ZipFile(ROOT / path) as archive:
            shape, values = read_array(archive, "native_regions", "<f4")
        regions, channels, time, height, width = shape
        assert channels == n
        sites = time*height*width
        limit = spec["ltx_sites_per_resolution"]
        for index in range(limit):
            i = index*(regions*sites-1)//max(1,limit-1)
            region, site = divmod(i,sites)
            row = values[region*n*sites+site:(region+1)*n*sites:sites]
            exact = 2 if all(struct.unpack('<I', struct.pack('<f', value))[0] & 65535 == 0 for value in row) else 4
            ratios = [value.as_integer_ratio() for value in row]
            grid = max(24, *(d.bit_length() - 1 for _, d in ratios))
            vector = [u*((1 << grid)//d) for u, d in ratios]
            yield ("LTX", meta["resolution"], region, site), vector, grid, spec["ltx_panel"], exact


def convnext_rows(spec):
    for layer, matrix, samples, indices in inputs(ROOT):
        rows = [integer_units(map(decoded, line)) for line in matrix]
        for i, words in zip(indices, samples, strict=True):
            activations, exponent = integer_units(map(decoded, words))
            output = []
            for w, e in rows:
                value = sum(weight*activation for weight,activation in zip(w,activations,strict=True))
                exp = exponent+e
                rational = value * Fraction(2)**exp
                output.append(decoded(rounded_word(rational)))
            vector, exponent = integer_units(output)
            grid = max(-exponent, 24)
            yield ("ConvNeXtV2", layer, i), [value << (grid+exponent) for value in vector], grid, spec["convnext_panel"], 4


def replay(spec):
    capture = json.loads(CAPTURE_PROTOCOL.read_bytes())
    results = []
    for source in (ltx_rows(spec,capture), convnext_rows(spec)):
        for label, x, grid, panel, exact in source:
            n = len(x)
            shift = panel.bit_length()-1
            assert panel == 1 << shift and n % panel == 0
            epsilon = 1 << (2*(grid+shift) + spec["epsilon_exponent"])
            vector = [v << shift for v in x]
            table, tail, costs = menus(vector,panel,exact,spec["mean_header_bytes"])
            for k in spec["tolerance_denominators"]:
                reference = oracle(table,tail,n,epsilon,k,costs,(0,2,3))
                centered = oracle(table,tail,n,epsilon,k,costs,(0,1,2,3))
                strict = causal(table,n,epsilon,k,(0,2,3))
                mean_route = causal(table,n,epsilon,k,(0,1,2,3))
                weak = causal(table,n,epsilon,k,(0,1,2,3),"prefix_only")
                informed = observed(table,tail,n,epsilon,k,(0,1,2,3),"summary")
                paired_hull = observed(table,tail,n,epsilon,k,(0,1,2,3),"hull")
                for choice in (strict,mean_route,informed,paired_hull):
                    assert centered[:2] <= choice[:2]
                    assert exact_case(table,tail,n,epsilon,k,choice[1],False)
                assert centered[:2] <= reference[:2]
                weak_pass = exact_case(table,tail,n,epsilon,k,weak[1],False)
                results.append(dict(label=label,k=k,panel=panel,stored_exact=(n-panel)*exact,oracle=reference,
                                    oracle_mean=centered,causal=strict,causal_mean=mean_route,prefix_only=weak,
                                    known_summary=informed,known_hull=paired_hull,
                                    prefix_pass=weak_pass,hull_points=sum(len(o.hull) for _, opts in table for o in opts),
                                    full_points=len(table)*panel*4))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    audited = controls()
    rows = replay(spec)
    summary = {}
    for model,k in product(("LTX","ConvNeXtV2"),spec["tolerance_denominators"]):
        group = [r for r in rows if r["label"][0] == model and r["k"] == k]
        summary[f"{model}/{k}"] = dict(
            rows=len(group), median={m:median(r[m][0] for r in group)
            for m in ("oracle","oracle_mean","causal","causal_mean","prefix_only","known_summary","known_hull")},
            exact=median(r["stored_exact"] for r in group), prefix_failures=sum(not r["prefix_pass"] for r in group),
            offline_better=sum(r["oracle_mean"][0] < r["oracle"][0] for r in group),
            streamed_better=sum(r["causal_mean"][0] < r["causal"][0] for r in group),
            streamed_worse=sum(r["causal_mean"][0] > r["causal"][0] for r in group),
            summary_better=sum(r["known_summary"][0] < r["causal_mean"][0] for r in group),
            hull_better=sum(r["known_hull"][0] < r["known_summary"][0] for r in group),
            summary_traffic=median(r["known_summary"][2] for r in group),
            hull_residence=median(r["known_hull"][3] for r in group),
            hull=sum(r["hull_points"] for r in group), pointwise=sum(r["full_points"] for r in group))
    output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), controls=audited, summary=summary, rows=rows)
    (output/"cases.json.gz").write_bytes(gzip.compress(json.dumps(report,separators=(",",":")).encode(),mtime=0))
    print(dict(controls=audited,rows=len(rows),summary=summary),flush=True)


if __name__ == "__main__":
    main()
