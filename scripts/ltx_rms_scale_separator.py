"""Separate precision choices at a recomputed RMS scale and price the coupling."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import gzip
from hashlib import sha256
from heapq import heappop, heappush
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import median
from typing import NamedTuple

from ltx_causal_normalized_codes import fit4, fixed_codes
from ltx_rms_prefix import LEVELS, PROTOCOL as CAPTURE_PROTOCOL, loaded


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/ltx-rms-scale-separator-20261216/protocol.json"


class Option(NamedTuple):
    energy: int
    price: int
    box: tuple | None


class State(NamedTuple):
    energy: int
    lo: int
    hi: int
    price: int
    codes: tuple


def interval(source, decoded, budget, k):
    """Find t >= 0 such that |k*t*decoded_i - k*source_i| <= budget."""
    low = (0, 1)
    high = None
    for x, q in zip(source, decoded, strict=True):
        if q == 0:
            if k * x > budget:
                return None
            continue
        lo, hi, d = k * x - budget, k * x + budget, k * q
        if lo * low[1] > low[0] * d:
            low = lo, d
        if high is None or hi * high[1] < high[0] * d:
            high = hi, d
    if high is not None and (high[0] == 0 or low[0] * high[1] > high[0] * low[1]):
        return None
    return low, high


def contains(box, a, b):
    if box is None:
        return False
    (ln, ld), hi = box
    if ln * ln * b > ld * ld * a:
        return False
    if hi is None:
        return True
    hn, hd = hi
    return a * hd * hd <= b * hn * hn


def intersect(a, b):
    (an, ad), ah = a
    (bn, bd), bh = b
    lower = (an, ad) if an * bd >= bn * ad else (bn, bd)
    if ah is None:
        return lower, bh
    if bh is None:
        return lower, ah
    upper = ah if ah[0] * bh[1] <= bh[0] * ah[1] else bh
    return lower, upper


def integer_energies(box, original, limit):
    if box is None:
        return None
    (ln, ld), hi = box
    if hi is None:
        lower = 1
    else:
        hn, hd = hi
        lower = (original * hd * hd + hn * hn - 1) // (hn * hn)
    upper = min(limit, original * ld * ld // (ln * ln)) if ln else limit
    return (lower, upper) if lower <= upper else None


def options(table, widths, original, budget, k, grid, offset):
    energies = [[grid * sum(z * z for z in candidate) for candidate in menu] for _, menu in table]
    limit = offset + sum(max(row) for row in energies)
    return [[Option(energy, width, integer_energies(interval(source, candidate, budget, k), original, limit))
             for candidate, energy, width in zip(menu, row, widths, strict=True)]
            for (source, menu), row in zip(table, energies, strict=True)]


def halves(menu, bounds):
    states = [State(0, *bounds, 0, ())]
    for options_row in menu:
        next_states = []
        for state in states:
            for code, option in enumerate(options_row):
                if option.box is None:
                    continue
                lo = max(state.lo, option.box[0])
                hi = min(state.hi, option.box[1])
                if lo <= hi:
                    next_states.append(State(state.energy + option.energy, lo, hi, state.price + option.price,
                                             (*state.codes, code)))
        states = next_states
    return states


class RangeMinimum:
    """Minimum active price over an inclusive interval of energy coordinates."""

    def __init__(self, coordinates):
        self.coords = sorted(set(coordinates))
        self.index = {value: i for i, value in enumerate(self.coords)}
        self.size = 1 << (len(self.coords) - 1).bit_length()
        self.tree = [None] * (2 * self.size)
        self.heaps = [[] for _ in self.coords]
        self.inactive = set()

    @staticmethod
    def minimum(a, b):
        if a is None:
            return b
        if b is None:
            return a
        return min(a, b)

    def set_at(self, slot):
        heap = self.heaps[slot]
        while heap and heap[0][2] in self.inactive:
            heappop(heap)
        current = self.size + slot
        self.tree[current] = heap[0] if heap else None
        while current > 1:
            current //= 2
            self.tree[current] = self.minimum(self.tree[2*current], self.tree[2*current+1])

    def insert(self, state, serial):
        i = self.index[state.energy]
        heappush(self.heaps[i], (state.price, state.codes, serial))
        self.set_at(i)

    def remove(self, state, serial):
        self.inactive.add(serial)
        self.set_at(self.index[state.energy])

    def query(self, lo, hi):
        left = self.size + bisect_left(self.coords, lo)
        right = self.size + bisect_right(self.coords, hi)
        best = None
        while left < right:
            if left & 1:
                best = self.minimum(best, self.tree[left])
                left += 1
            if right & 1:
                right -= 1
                best = self.minimum(best, self.tree[right])
            left //= 2
            right //= 2
        return best


def join(left, right, offset):
    if not left or not right:
        return None, 0
    candidates = RangeMinimum(r.energy for r in right)
    entered = sorted((r.lo - r.energy - offset, i) for i, r in enumerate(right))
    left_now = right_now = 0
    expired = sorted((r.hi - r.energy - offset, i) for i, r in enumerate(right))
    selection, queries = None, 0
    for part in sorted(left):
        energy = part.energy
        while left_now < len(entered) and entered[left_now][0] <= energy:
            _, i = entered[left_now]
            candidates.insert(right[i], i)
            left_now += 1
        while right_now < len(expired) and expired[right_now][0] < energy:
            _, i = expired[right_now]
            candidates.remove(right[i], i)
            right_now += 1
        choice = candidates.query(part.lo - energy - offset, part.hi - energy - offset)
        queries += 1
        if choice is not None:
            price, codes, index = choice
            other = right[index]
            final = part.energy + other.energy + offset
            assert max(part.lo, other.lo) <= final <= min(part.hi, other.hi)
            candidate = part.price + price, part.codes + codes
            if selection is None or candidate < selection:
                selection = candidate
    return selection, queries


def exhaustive(menu, offset, tail_box):
    best = None
    for codes in product(*(range(len(row)) for row in menu)):
        group = [row[code] for row, code in zip(menu, codes, strict=True)]
        energy = offset + sum(x.energy for x in group)
        if tail_box[0] <= energy <= tail_box[1] and all(
            x.box is not None and x.box[0] <= energy <= x.box[1] for x in group
        ):
            candidate = sum(x.price for x in group), codes
            if best is None or candidate < best:
                best = candidate
    return best


def direct(source, decoded, a, b, peak, k):
    """Independent exact per-coordinate check, without building scale intervals."""
    for x, q in zip(source, decoded, strict=True):
        target = (k*q)**2 * a
        low = max(0, k*x - peak)
        high = k*x + peak
        if not low*low*b <= target <= high*high*b:
            return False
    return True


def safe_tail(a, b, observed_peak, grid, k, split):
    """Guard the suffix after the prefix; a split uses its required energy."""
    simple = ((k - 1, k), (k + 1, k))
    if contains(simple, a, b):
        return True
    if not split:
        return False
    half_budget = ((k - 2, k), (k + 2, k))
    threshold = grid * observed_peak**2
    return (contains(half_budget, a, b)
            and contains(simple, 4*a + threshold, 4*b + threshold))


def causal(table, widths, epsilon, grid, k, policy="strict"):
    """Protect any exact suffix using only visible prefix energy and amplitudes."""
    old_x = old_q = epsilon
    keep = ((0, 1), None)
    observed_peak = 0
    selection = []
    for source, menu in table:
        source_energy = grid * sum(x*x for x in source)
        old_x += source_energy
        observed_peak = max(observed_peak, max(source))
        for code, decoded in enumerate(menu):
            seen = interval(source, decoded, observed_peak, k)
            if seen is None:
                continue
            box = intersect(keep, seen)
            new_q = old_q + grid * sum(q*q for q in decoded)
            if not contains(box, old_x, new_q):
                continue
            if policy != "prefix_only" and not (contains(box, 1, 1) and safe_tail(
                old_x, new_q, observed_peak, grid, k, policy == "split"
            )):
                continue
            keep, old_q = box, new_q
            selection.append(code)
            break
        else:
            if policy == "prefix_only":
                return None
            assert policy == "split"
            # Exact continuation narrows the prior set of possible suffixes.
            keep = intersect(keep, interval(source, source, observed_peak, k))
            old_q += source_energy
            assert contains(keep, old_x, old_q) and contains(keep, 1, 1)
            selection.append(len(menu) - 1)
    return sum(widths[code] for code in selection), tuple(selection)


def check_finite_selection(selection, table, tail, original, epsilon, grid, k):
    joined = [z for (x, row), c in zip(table, selection, strict=True) for z in row[c]] + tail
    source = [z for x, row in table for z in x] + tail
    assert original == epsilon + grid * sum(x*x for x in source)
    result_energy = epsilon + grid * sum(x*x for x in joined)
    return direct(source, joined, original, result_energy, max(source), k)


def problem(table, tail, widths, original, peak, epsilon, grid, k):
    fixed = epsilon + grid * sum(z*z for z in tail)
    menu = options(table, widths, original, peak, k, grid, fixed)
    limit = fixed + sum(max(option.energy for option in row) for row in menu)
    bounds = integer_energies(interval(tail, tail, peak, k), original, limit)
    assert bounds is not None and bounds[0] <= original <= bounds[1]
    return menu, fixed, bounds


def fixture_controls():
    fixtures = Random(87)
    cases = 0
    for _ in range(160):
        n = fixtures.choice((3, 4, 5))
        table = []
        for _ in range(n):
            x = [fixtures.randrange(10) for _ in range(3)]
            menu = [[max(0, v + fixtures.randrange(-3, 4)) for v in x], [2*v for v in x], x]
            table.append((x, menu))
        tail = [fixtures.randrange(10) for _ in range(3)]
        epsilon, grid, k = fixtures.choice((1, 3)), fixtures.choice((1, 9)), fixtures.choice((2, 4, 8))
        widths = (2, 4, 7)
        x = [v for panel, _ in table for v in panel] + tail
        a = epsilon + grid * sum(v*v for v in x)
        menu, fixed, bounds = problem(table, tail, widths, a, max(x), epsilon, grid, k)
        expected = None
        for codes in product(range(3), repeat=n):
            actual = check_finite_selection(codes, table, tail, a, epsilon, grid, k)
            b = fixed + sum(row[code].energy for row, code in zip(menu, codes, strict=True))
            boxes = [row[code].box for row, code in zip(menu, codes, strict=True)]
            assert actual == (bounds[0] <= b <= bounds[1]
                              and all(box is not None and box[0] <= b <= box[1] for box in boxes))
            if actual:
                value = sum(widths[code] for code in codes), codes
                if expected is None or value < expected:
                    expected = value
            cases += 1
        left, right = halves(menu[:n//2], bounds), halves(menu[n//2:], bounds)
        chosen, _ = join(left, right, fixed)
        assert chosen == expected == exhaustive(menu, fixed, bounds)
        for policy in ("strict", "split"):
            answer = causal(table, widths, epsilon, grid, k, policy)
            assert check_finite_selection(answer[1], table, tail, a, epsilon, grid, k)
            assert answer >= expected
    # A gain can pass for the visible prefix and fail when exact values join.
    table = [([100], [[200], [100]])]
    tail = [100]
    assert causal(table, (1, 2), 1, 1, 16, policy="prefix_only")[1] == (0,)
    assert causal(table, (1, 2), 1, 1, 16)[1] == (1,)
    assert not check_finite_selection((0,), table, tail, 20001, 1, 1, 16)
    # The exact tail has limited peak magnitude when its energy is small.
    table = [([100, 60], [[106, 66], [100, 60]])]
    assert causal(table, (1, 2), 1, 1, 16, "strict")[1] == (1,)
    assert causal(table, (1, 2), 1, 1, 16, "split")[1] == (0,)
    for x, y in product(range(128), repeat=2):
        assert check_finite_selection((0,), table, [x, y], 13601+x*x+y*y, 1, 1, 16)
        cases += 1
    return cases


def table_for(source, panel, exact, config, capture):
    widths = panel//2 + config["fitted_scale_bytes"], panel + 1, panel * exact
    panels = [source[i:i + panel] for i in range(0, len(source) - panel, panel)]
    data = [(x, [fit4(x, config["int4_limit"], config["scale_significand_bits"]),
                 fixed_codes(x, LEVELS[1], capture["grid_bits"]), x]) for x in panels]
    return data, widths


def replay(spec, config, capture):
    grid = capture["epsilon_denominator"]
    epsilon = capture["channels"] << (2 * capture["grid_bits"])
    denominators = spec["tolerance_denominators"]
    records, short_rows = [], Counter()
    for path, meta in capture["archives"].items():
        for region, site, exact, x in loaded(meta, path, capture["grid_bits"]):
            width = capture["panel"]
            widths = [width]
            resolution = meta["resolution"]
            if meta["call"] == config["shared_search_call"] and short_rows[resolution] < spec["small_panel_sites_per_resolution"]:
                widths.append(spec["small_panel_width"])
                short_rows[resolution] += 1
            original = epsilon + grid * sum(v*v for v in x)
            peak = max(x)
            for panel in widths:
                table, prices = table_for(x, panel, exact, config, capture)
                tail = x[-panel:]
                cut = len(table) // 2
                annotations = dict(call=meta["call"], resolution=resolution, region=region, site=site, panel=panel)
                for k in denominators:
                    menu, fixed, bounds = problem(table, tail, prices, original, peak, epsilon, grid, k)
                    left = halves(menu[:cut], bounds)
                    right = halves(menu[cut:], bounds)
                    best, queries = join(left, right, fixed)
                    if panel == width:
                        assert best == exhaustive(menu, fixed, bounds)
                    assert best is not None and check_finite_selection(best[1], table, tail, original, epsilon, grid, k)
                    streamed = causal(table, prices, epsilon, grid, k)
                    assert check_finite_selection(streamed[1], table, tail, original, epsilon, grid, k)
                    assert best <= streamed
                    split = causal(table, prices, epsilon, grid, k, "split")
                    assert check_finite_selection(split[1], table, tail, original, epsilon, grid, k)
                    assert best <= split
                    weak = causal(table, prices, epsilon, grid, k, policy="prefix_only")
                    weak_pass = weak is not None and check_finite_selection(weak[1], table, tail, original, epsilon, grid, k)
                    all_narrow = check_finite_selection((0,) * len(table), table, tail, original, epsilon, grid, k)
                    independent = tuple(min((opt.price, i) for i, opt in enumerate(row)
                                            if opt.box is not None)[1] for row in menu)
                    legal_after_join = check_finite_selection(independent, table, tail, original, epsilon, grid, k)
                    records.append(dict(**annotations, k=k, offline=best, causal=streamed, causal_split=split, prefix_only=weak,
                                        prefix_pass=weak_pass, all_int4_pass=all_narrow, independent_pass=legal_after_join,
                                        full_bytes=len(table)*prices[-1], half_states=[len(left),len(right)], queries=queries,
                                        pairs=len(left)*len(right), exact_full_checks=3**len(table) if panel == width else 0))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    protocol = PROTOCOL.read_bytes()
    spec = json.loads(protocol)
    config = json.loads((ROOT / spec["code_protocol"]).read_bytes())
    capture = json.loads(CAPTURE_PROTOCOL.read_bytes())
    controls = fixture_controls()
    records = replay(spec, config, capture)
    data = {}
    for panel, tol in product((capture["panel"], spec["small_panel_width"]), spec["tolerance_denominators"]):
        selected = [r for r in records if r["panel"] == panel and r["k"] == tol]
        if not selected:
            continue
        data[f"{panel}/{tol}"] = dict(positions=len(selected),
            offline_median=median(r["offline"][0] for r in selected), causal_median=median(r["causal"][0] for r in selected),
            split_median=median(r["causal_split"][0] for r in selected),
            split_better=sum(r["causal_split"][0] < r["causal"][0] for r in selected),
            split_worse=sum(r["causal_split"][0] > r["causal"][0] for r in selected),
            same_bytes=sum(r["offline"][0] == r["causal"][0] for r in selected),
            prefix_failures=sum(not r["prefix_pass"] for r in selected),
            independent_failures=sum(not r["independent_pass"] for r in selected), queries=sum(r["queries"] for r in selected),
            pairs=sum(r["pairs"] for r in selected), full_checks=sum(r["exact_full_checks"] for r in selected))
    output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=sha256(protocol).hexdigest(), controls=controls, summary=data, records=records)
    (output / "cases.json.gz").write_bytes(gzip.compress(json.dumps(report, separators=(",", ":")).encode(), mtime=0))
    print(dict(controls=controls, row_count=len(records), summary=data), flush=True)


if __name__ == "__main__":
    main()
