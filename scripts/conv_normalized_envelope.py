"""Separate geometric admission loss from source-observation loss."""

import argparse
from collections import Counter
from decimal import Decimal, localcontext
from functools import cache
from itertools import groupby, product
import json
from pathlib import Path

from audit_conv_budgeted_issues import block_inputs
from audit_conv_lattice_promotion import AXIS
from conv_normalized_readout import capture_key, readout_key, records, reduce_pair
from conv_receiver_energy import PIXELS, ROOT, inputs


PROTOCOL = ROOT / "data/conv-normalized-envelope-20261216/protocol.json"


def admitted(radius, visible, full, inverse_tolerance):
    """Squared radius, visible/full energy floors, tolerance 1/k."""
    k = inverse_tolerance
    hidden = max(0, full-visible)
    if hidden >= visible and (hidden-visible)**2 >= hidden*radius:
        # The full-energy floor excludes the unconstrained maximizer.
        lhs = (k+1)**2 * (full+radius) - k*k*full
        return lhs*lhs >= 4*(k+1)**4*hidden*radius
    return radius*k*k*(k+1)**2 <= visible*(2*k+1)**2


def relative_ceiling(radius, visible, full):
    """Evaluate the extremizer independently of the squared test."""
    with localcontext() as context:
        context.prec = 70
        b, r = Decimal(visible), Decimal(radius).sqrt()
        extremum = ((r*r+4*b).sqrt()+r)/2
        lower = Decimal(max(0, full-visible)).sqrt()
        t = max(extremum, lower)
        ratio = ((b+t*t)/(b+(t-r)**2)).sqrt()
        return ratio-1


def bound_test(radius, visible, full, tolerances):
    # Avoid comparisons sensitive to an exactly represented threshold
    # perturbed by Decimal rounding.
    certified = {k for k in tolerances if admitted(radius, visible, full, k)}
    ceiling = relative_ceiling(radius, visible, full)
    with localcontext() as context:
        context.prec = 70
        for k in tolerances:
            target = Decimal(1)/k
            if abs(ceiling-target) > Decimal("1e-60"):
                assert (k in certified) == (ceiling <= target)
    return certified


def controls(tolerances):
    for r2, visible, full in product(range(20), range(1, 21), range(1, 41)):
        bound_test(r2, visible, full, tolerances)
    # Both single-floor tests are too weak to prove 20%,
    # even with the two floors supplied exactly.
    assert admitted(16, 100, 500, 5)
    assert not admitted(16, 100, 100, 5)
    assert 16*6**2 > 500  # triangle inequality using full energy only


def add(a, b):
    return a[0]+b[0], a[1]+b[1]


def scale(s, bound):
    a, b = bound
    return (s*a, s*b) if s >= 0 else (s*b, s*a)


def distance(bound):
    a, b = bound
    return max(0, a, -b)


def signed_interval(weights, masses):
    lo, hi = min(weights), max(weights)
    (p0, p1), (n0, n1) = masses
    return lo*(p0 if lo >= 0 else p1)-hi*(n1 if hi >= 0 else n0), (
        hi*(p1 if hi >= 0 else p0)-lo*(n0 if lo >= 0 else n1))


def expand_masses(encoded):
    return {int(pixel): tuple((a << shift, b << shift) for a, b in bounds)
            for pixel, (shift, bounds) in encoded.items()}


def direct_rows(packets):
    outputs = len(packets[0][1])
    return [{PIXELS[j]: tuple(2*w for w in packets[j][1][i//4])
             for j in range(9*(i%4), 9*(i%4+1))} for i in range(4*outputs)]


def combine(parts):
    by_pixel = {}
    for gain, row in parts:
        if gain:
            for pixel, weights in row.items():
                by_pixel.setdefault(pixel, []).append((gain, weights))
    return {p: tuple(sum(f*w for (f, _), w in zip(items, lane, strict=True))
                    for lane in zip(*(weights for _, weights in items), strict=True))
            for p, items in by_pixel.items()}


def row_interval(row, masses):
    out = (0, 0)
    for p, weights in row.items():
        out = add(out, signed_interval(weights, masses[p]))
    return out


def draw_full(direct, mask, masses, sign, epsilon):
    # Direct convolution is algebraically the same full vector.
    individual = [tuple(max(0, x) for x in row_interval(row, masses)) for row in direct]
    visible = 0
    for i in range(0, len(direct), 2):
        separate = add(individual[i], scale(sign, individual[i+1]))
        if None not in mask[i:i+2]:
            folded = combine(((mask[i], direct[i]), (sign*mask[i+1], direct[i+1])))
            a, b = row_interval(folded, masses)
            separate = max(a, separate[0]), min(b, separate[1])
        assert separate[0] <= separate[1]
        visible += distance(separate)**2
    # Pair coordinates have squared normalization factor 1/2.
    b = 2*epsilon + visible
    full = max(b, 2*(epsilon+sum(a*a for a, _ in individual)))
    return b, full


def dropped_rows(mode, packets, dropped, mask, output):
    for j in dropped:
        _, weights, gains = packets[j]
        coefficient = 2*(mask[output] or 0)*gains[output%4]
        if coefficient:
            if mode == "im2col":
                spatial = ((PIXELS[j], 1),)
            else:
                a, b = divmod(j, 4)
                spatial = tuple((4*y+x, sy*sx)
                                for (y, sy), (x, sx) in product(AXIS[a], AXIS[b]))
            yield {p: tuple(coefficient*s*w for w in weights[output//4]) for p, s in spatial}


def source_radius(mode, packets, dropped, mask, masses, delta):
    separate = folded = 0
    for i in range(0, len(delta), 2):
        assert delta[i]**2 == delta[i+1]**2
        parts = list(dropped_rows(mode, packets, dropped, mask, i))
        loose = (0, 0)
        for row in parts:
            loose = add(loose, row_interval(row, masses))
        joint = row_interval(combine((1, row) for row in parts), masses)
        assert loose[0] <= joint[0] <= delta[i] <= joint[1] <= loose[1]
        # Twice the hidden energy per pair and twice the global energy unit.
        separate += 4*max(map(abs, loose))**2
        folded += 4*max(map(abs, joint))**2
    return separate, folded


def twice_mass(vector, epsilon):
    return 2*(sum(t*t for t in vector)+epsilon)


def analyze(cfg):
    tolerances = cfg["tolerances"]
    controls(tolerances)
    _, native, old, raw = inputs()
    references = {capture_key(row): row["reference"] for row in old
                  if row["path"] == "im2col" and row["bits"] == 8}
    observed = {capture_key(row): row["observations"] for row in
                records("ingress-mass", cfg["observation_sha256"])}
    schedules = records("local-cutoff", cfg["schedule_sha256"])
    unique_counts, timings, witnesses = {}, {}, {}
    nonempty = 0
    for key, group in groupby(schedules, capture_key):
        source, family = key
        reference = references[key]
        epsilon = len(reference) << (cfg["epsilon_exponent"] - 2*cfg["activation_unit_exponent"])
        packets = {mode: list(block_inputs(raw[source], native["active_outputs"], family, mode))
                   for mode in ("im2col", "winograd")}
        direct = direct_rows(packets["im2col"])
        views = {(o["bits"], readout_key(v)): v for o in observed[key]
                 if o["policy"] == "streamed" for v in o["views"]}
        masses = {o["bits"]: expand_masses(o["encoded"]) for o in observed[key]
                  if o["policy"] == "streamed"}

        @cache
        def replay(mode, join, bits, dropped):
            mask = tuple(views[bits, (mode, "relu", join)]["sealed"])
            sign = 1 if join == "sum" else -1
            full = list(map(lambda x: max(0, x), reference))
            delta = [0]*len(reference)
            for j in dropped:
                values, weights, gains = packets[mode][j]
                for o, row in enumerate(weights):
                    term = 2*sum(x*w for x, w in zip(values, row, strict=True))
                    for i, g in enumerate(gains, start=4*o):
                        if g:
                            assert mask[i] == 1 and reference[i] >= 0 or mask[i] == 0 and reference[i] <= 0
                            delta[i] += term*g*mask[i]
            assert not any(reduce_pair(delta, sign))
            partial = [x-d for x, d in zip(full, delta, strict=True)]
            assert any(reduce_pair(full, sign))
            exact = twice_mass(full, epsilon)
            approximate = twice_mass(partial, epsilon)
            exact_b = 2*epsilon + sum(t*t for t in reduce_pair(full, sign))
            exact_r = 2*sum(t*t for t in delta)
            source_b, source_a = draw_full(direct, mask, masses[bits], sign, epsilon)
            loose, folded = source_radius(mode, packets[mode], dropped, mask, masses[bits], delta)
            assert 0 < source_b <= exact_b <= min(exact, approximate)
            assert source_b <= source_a <= exact and exact_r <= folded <= loose
            realized = {k for k in tolerances
                        if (k-1)**2*approximate <= k*k*exact <= (k+1)**2*approximate}
            observer = {
                "oracle_visible": bound_test(exact_r, exact_b, exact_b, tolerances),
                "oracle_joint": bound_test(exact_r, exact_b, exact, tolerances),
                "oracle_radius_source_joint": bound_test(exact_r, source_b, source_a, tolerances),
                "source_separate": bound_test(loose, source_b, source_a, tolerances),
                "source_folded": bound_test(folded, source_b, source_a, tolerances),
            }
            assert observer["source_separate"] <= observer["source_folded"] <= observer[
                "oracle_radius_source_joint"] <= observer["oracle_joint"] <= realized
            assert observer["oracle_visible"] <= observer["oracle_joint"]
            tested = dict(realized=realized, **observer)
            name = f"{mode}/{join}/{bits}"
            unique = unique_counts.setdefault(name, Counter())
            unique["vectors"] += 1
            unique["source_folding_improves_radius"] += folded < loose
            for method, passed in tested.items():
                for k in passed:
                    unique[f"{method}/{k}"] += 1
            return tested, dict(exact=exact, approximate=approximate, visible=exact_b,
                                radius=exact_r, source_visible=source_b, source_full=source_a,
                                separate=loose, folded=folded)

        for record in group:
            if (record["mode"], record["region"], record["cut"]) != ("winograd", "relu", "fused"):
                continue
            dropped = tuple(sorted(record["timings"]["local"]["skipped"]))
            if not dropped:
                continue
            nonempty += 1
            name = f'{record["mode"]}/{record["join"]}/{record["bits"]}'
            counters = timings.setdefault(name, Counter())
            counters["nonempty_schedules"] += 1
            tested, energies = replay(record["mode"], record["join"], record["bits"], dropped)
            for method, passes in tested.items():
                for k in passes:
                    counters[f"{method}/{k}"] += 1
                    baseline = record["timings"]["baseline"]
                    earlier = record["timings"]["local"]["done"] < baseline
                    counters[f"{method}/{k}/model_time_win"] += earlier
                    if method == "oracle_joint" and k not in tested["oracle_visible"]:
                        witnesses.setdefault(f"{name}/{k}", dict(case=record, **energies))
    assert nonempty == 1948
    return dict(unique=unique_counts, schedules=timings, witnesses=witnesses, controls=16000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    target.mkdir(parents=True, exist_ok=True)
    result = analyze(json.loads(PROTOCOL.read_bytes()))
    (target/"summary.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(json.dumps(result["schedules"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
