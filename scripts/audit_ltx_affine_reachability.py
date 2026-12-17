"""Bound affine panel repairs at a native LTX conv1-to-RMSNorm cut."""

import argparse
from bisect import bisect_left
import gzip
from itertools import product
import json
from math import frexp, fsum, ldexp, sqrt
from pathlib import Path
from struct import pack, unpack

from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, SCHEMES
from ltx_norm2_lowering_comparison import EPSILON, compare, energy, load_norm_operator, norm_sources


PANEL = 128
BOOKS = {"INT4": tuple(range(-7, 8)),
         "E2M1": (-6, -4, -3, -2, -1.5, -1, -.5, 0, .5, 1, 1.5, 2, 3, 4, 6)}
PROBE_RANKS = (2, 4, 8)
PROBES = tuple(tuple((-1 if (code & j).bit_count() % 2 else 1) for j in range(PANEL))
               for code in range(1, max(PROBE_RANKS) + 1))


def dot(left, right):
    return fsum(x * y for x, y in zip(left, right, strict=True))


def f32(value):
    return unpack("<f", pack("<f", value))[0]


def groups(row):
    return [row[i:i + PANEL] for i in range(0, len(row), PANEL)]


def panel_cast(row, book):
    peak = max(map(abs, row))
    if not peak:
        return list(row)
    _, exponent = frexp(peak / book[-1])
    unit = ldexp(1., exponent - 1)
    if book[-1] * unit < peak:
        unit *= 2
    result = []
    for x in row:
        value = x / unit
        top = bisect_left(book, value)
        assert top < len(book)
        low = max(0, top - 1)
        code = min((low, top), key=lambda k: (abs(value - book[k]), (k - len(book) // 2) % 2))
        result.append(unit * book[code])
    return result


def stats(reference, candidate):
    size = len(candidate)
    mean_x = fsum(reference) / size
    mean_y = fsum(candidate) / size
    centered = [y - mean_y for y in candidate]
    denom = energy(centered)
    gain = (dot([x - mean_x for x in reference], centered) / denom) if denom else 0.
    return mean_x, mean_y, centered, gain


def space(reference, candidate):
    mean_x, _, centered, gain = stats(reference, candidate)
    fit = [mean_x + gain * y for y in centered]
    return energy(fit), energy(x - a for x, a in zip(reference, fit, strict=True))


def finite_coefficients(reference, candidate):
    mean_x, mean_y, _, gain = stats(reference, candidate)
    gain = f32(min(2., max(.5, gain)))
    return gain, f32(mean_x - gain * mean_y)


def finite_apply(row, descriptors):
    return [f32(f32(g * x) + b) for panel, (g, b) in zip(groups(row), descriptors, strict=True) for x in panel]


def probe_lower(reference, candidate):
    assert len(reference) == len(candidate) == PANEL
    x = [dot(q, reference) for q in PROBES]
    y = [dot(q, candidate) for q in PROBES]
    residuals = []
    for rank in PROBE_RANKS:
        norm = energy(y[:rank])
        coeff = dot(x[:rank], y[:rank]) / norm if norm else 0.
        residuals.append(energy(a-coeff*b for a, b in zip(x[:rank], y[:rank], strict=True))/PANEL)
    return residuals


def profile(chi, beta, rho, tail, t):
    return tail + (beta-rho*t)**2 + (chi-sqrt(max(0., 1-t*t)))**2


def minimize_profile(chi, beta, rho, tail, eta_ratio):
    """Minimize on the closed profile, including the infinite-gain limit."""
    best = min(profile(chi, beta, rho, tail, t) for t in (0., 1.))
    if chi == 0.:
        return best
    cross = beta*rho
    left = sqrt(1-(chi/eta_ratio)**(2/3)) if chi < eta_ratio else 0.

    def derivative_positive(t):
        radial = sqrt(max(0., 1-t*t))
        return chi*t > (eta_ratio*t+cross)*radial

    if derivative_positive(left):
        return best
    right = 1.
    for _ in range(48):
        middle = (left+right)*.5
        if derivative_positive(middle):
            right = middle
        else:
            left = middle
    return min(best, profile(chi, beta, rho, tail, (left+right)*.5))


def one_panel(reference, candidate, start, signal, projection, unavailable):
    stop = start + PANEL
    outside_ref = reference[:start] + reference[stop:]
    outside_candidate = candidate[:start] + candidate[stop:]
    b_energy = energy(outside_candidate)
    eta = len(candidate) * EPSILON
    denominator = energy(reference) + eta
    chi = sqrt(projection / denominator)
    if b_energy:
        along = dot(outside_ref, outside_candidate) / b_energy
        outside_error = energy(x - along*y for x, y in zip(outside_ref, outside_candidate, strict=True))
        beta = along * sqrt(b_energy / denominator)
    else:
        outside_error = energy(outside_ref)
        beta = 0.
    rho = sqrt(b_energy / (b_energy+eta))
    tail = (outside_error+unavailable) / denominator
    return len(candidate) * minimize_profile(chi, beta, rho, tail, eta / (b_energy+eta)) / signal


def controls():
    cases = 0
    for chi, beta, rho in product((0., .05, .2, .8), (-.6, -.15, 0., .2, .5), (0., .25, .6, .99)):
        eta = 1-rho*rho
        best = minimize_profile(chi, beta, rho, .01, eta)
        points = [i/2048 for i in range(2049)]
        grid = min(profile(chi, beta, rho, .01, z) for z in points)
        assert best <= grid + 3e-15 and grid - best < 2e-4
        cases += len(points)
    assert all(fsum(v) == 0. for v in PROBES)
    assert all(dot(a, b) == (PANEL if a == b else 0.) for a, b in product(PROBES, repeat=2))
    assert probe_lower(PROBES[1], PROBES[0]) == [PANEL] * len(PROBE_RANKS)
    assert probe_lower(PROBES[0], PROBES[0]) == [0.] * len(PROBE_RANKS)
    return cases + 2


def site(reference, candidate, calibration):
    signal, before, _, _ = compare(reference, candidate)
    assert signal > 0
    ref_energy = energy(reference)
    r_panels, y_panels = groups(reference), groups(candidate)
    panels = [space(r, y) for r, y in zip(r_panels, y_panels, strict=True)]
    chosen = max(range(len(y_panels)), key=lambda k: energy(y_panels[k]))
    start = chosen*PANEL
    proj, unavailable = panels[chosen]
    full = one_panel(reference, candidate, start, signal, energy(r_panels[chosen]), 0.)
    affine = one_panel(reference, candidate, start, signal, proj, unavailable)
    upper = candidate[:start] + reference[start:start+PANEL] + candidate[start+PANEL:]
    _, overwrite, _, _ = compare(reference, upper)
    descriptors = [finite_coefficients(r, y) for r, y in zip(r_panels, y_panels, strict=True)]
    _, oracle_fit, _, _ = compare(reference, finite_apply(candidate, descriptors))
    _, carried, _, _ = compare(reference, finite_apply(candidate, calibration))
    lower = sum(r for _, r in panels) / ref_energy
    directions = list(zip(*(probe_lower(r, y) for r, y in zip(r_panels, y_panels, strict=True)), strict=True))
    ref_upper = sqrt(energy(candidate)) + 1.25*sqrt(energy(x-y for x, y in zip(reference, candidate, strict=True)))
    bounds = {f"signed_probes_{rank}": fsum(components)/ref_upper**2
              for rank, components in zip(PROBE_RANKS, directions, strict=True)}
    assert all(bound <= lower + 2e-12 for bound in bounds.values())
    assert full <= affine + 2e-12 and full <= overwrite/signal + 2e-12
    assert affine <= before/signal + 2e-12 and lower <= affine + 2e-12
    return dict(signal=signal, none=before/signal, whole=space(reference, candidate)[1]/ref_energy,
                all_affine=lower, one_full=full, one_affine=affine,
                exact_overwrite=overwrite/signal, per_site_fit=oracle_fit/signal, carried=carried/signal, **bounds)


def region_records(shape, reference, arrays, operator):
    regions, channels = shape[:2]
    count = 32
    width = count*channels
    data = []
    for region in range(regions):
        begin = region*width
        refs = [list(reference[begin+i:begin+width:count]) for i in range(count)]
        for mode, source in arrays.items():
            raw = [list(source[begin+i:begin+width:count]) for i in range(count)]
            for cut in ("FP32", *BOOKS):
                values = raw if cut == "FP32" else [
                    [x for panel in groups(row) for x in panel_cast(panel, BOOKS[cut])] for row in raw]
                coefficients = [finite_coefficients(x, y) for x, y in zip(groups(refs[0]), groups(values[0]), strict=True)]
                sites = [site(ref, value, coefficients) for ref, value in zip(refs[1:], values[1:], strict=True)]
                signal = fsum(s["signal"] for s in sites)
                pooled = {key: fsum(s[key]*s["signal"] for s in sites)/signal for key in sites[0] if key != "signal"}
                data.append(dict(operator=operator, region=region, channels=channels, route=mode,
                                 return_cut=cut, signal=signal, squared_ratios=pooled,
                                 worsened=sum(s["carried"] > s["none"] for s in sites)))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = controls()
    raw = ARCHIVE / CAPTURE / "report.json.gz"
    report = json.loads(gzip.decompress(raw.read_bytes()))
    identities, provenance = norm_sources(report)
    result = []
    for op in report["operators"]:
        if not op["layer"].endswith(".conv1.conv"):
            continue
        inputs = load_norm_operator(op, identities)
        result.extend(region_records(*inputs, op["operator"]))
        print(f"Operator {op['operator']} complete", flush=True)
    assert len(result) == 630 and len(SCHEMES) == 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(controls=cases, records=result, provenance=provenance)
    args.output.write_bytes(gzip.compress(json.dumps(payload, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    main()
