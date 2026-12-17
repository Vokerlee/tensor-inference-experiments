"""Finite integer convolution through a common residual and ReLU receiver."""

from fractions import Fraction
from itertools import product
from random import Random

from contrast_operand_lowering import dot, quantize, round_binary
from paired_convolution_lowering import INPUT, KERNEL_X2, OUTPUT, two_axes
from receiver_bank_service import direct_operands, winograd_operands
from spatial_receiver_issue_floor import dependencies


OUTPUTS = 8
CASES = ("balanced", "outlier", "cancellation")


def construction(channels, case):
    generator = Random(91317 + 3 * channels + CASES.index(case))
    activation = {(y, x, c): generator.randint(-15, 15)
                  for y, x, c in product(range(4), range(4), range(channels))}
    if case == "outlier":
        for y, x in product(range(4), repeat=2):
            activation[y, x, (y * 5 + x * 7) % channels] *= 32
    if case == "cancellation":
        for y, x, c in product(range(4), range(4), range(1, channels, 2)):
            activation[y, x, c] = activation[y, x, c - 1] + generator.randrange(-1, 2)
    kernels = [{(y, x, c): generator.randint(-15, 15)
                for y, x, c in product(range(3), range(3), range(channels))} for _ in range(OUTPUTS)]
    if case == "cancellation":
        for kernel in kernels:
            for y, x, c in product(range(3), range(3), range(1, channels, 2)):
                kernel[y, x, c] = -kernel[y, x, c - 1]
    skips = {(site, out): generator.randint(-16, 16)
             for site, out in product(product(range(2), repeat=2), range(OUTPUTS))}
    return activation, kernels, skips


def transformed(operand, size, channels, matrix):
    return [two_axes(matrix, tuple(tuple(operand[y, x, c] for x in range(size)) for y in range(size)))
            for c in range(channels)]


def rounded(value):
    return round_binary(value, -2, 24, -149)


def compare_all_sites(channels, width, case, bits=8):
    source, weights, residual = construction(channels, case)
    sites = tuple(product(range(2), repeat=2))
    tile = transformed(source, 4, channels, INPUT)
    transformed_weights = [transformed(w, 3, channels, KERNEL_X2) for w in weights]
    references, profiles = {}, {}
    for site, out in product(sites, range(OUTPUTS)):
        y, x = site
        truth = 4 * sum(source[y + dy, x + dx, c] * weights[out][dy, dx, c]
                        for dy, dx, c in product(range(3), range(3), range(channels)))
        references[site, out] = truth
        native = sum(OUTPUT[y][i] * OUTPUT[x][j] * sum(
            a[i][j] * b[i][j] for a, b in zip(tile, transformed_weights[out], strict=True))
            for i, j in dependencies((site,)))
        assert native == truth

    for route in ("direct", "winograd"):
        operands = (direct_operands(sites, channels, width, "raster") if route == "direct"
                    else winograd_operands(sites, channels, width, "raster"))
        partials = {}
        for op in operands:
            y, x = op.coordinate
            if route == "direct":
                left = tuple(source[word] for word in op.words)
                right = [tuple(w[dy - y, dx - x, c] for dy, dx, c in op.words) for w in weights]
            else:
                start = op.words[0][2]
                group = range(start, start + op.lanes)
                left = tuple(tile[c][y][x] for c in group)
                right = [tuple(w[c][y][x] for c in group) for w in transformed_weights]
            cast = quantize(left, bits)
            for out, group in enumerate(right):
                key = (op.coordinate, out)
                value = dot(cast, quantize(group, 8))
                if route == "direct":
                    value *= 4
                partials[key] = rounded(partials.get(key, 0) + rounded(value))
        scores = {}
        separable = {}
        for site, out in product(sites, range(OUTPUTS)):
            if route == "direct":
                raw = partials[site, out]
            else:
                y, x = site
                raw = 0
                for i, j in sorted(dependencies((site,))):
                    raw = rounded(raw + OUTPUT[y][i] * OUTPUT[x][j] * partials[(i, j), out])
                value = separable_inverse(site, out, partials)
                separable[site, out] = receiver_score(references[site, out], value, residual[site, out])
            scores[site, out] = receiver_score(references[site, out], raw, residual[site, out])
        profiles[route] = scores
        if separable:
            profiles["winograd-separable"] = separable
    return profiles


def separable_inverse(site, out, partials):
    y, x = site
    result = 0
    for j, right in enumerate(OUTPUT[x]):
        if not right:
            continue
        intermediate = 0
        for i, left in enumerate(OUTPUT[y]):
            if left:
                intermediate = rounded(intermediate + left * partials[(i, j), out])
        result = rounded(result + right * intermediate)
    return result


def receiver_score(exact, estimate, residual):
    reference = max(0, exact + 4 * residual)
    observed = max(0, estimate + 4 * residual)
    return reference**2, (reference - observed)**2, max(0, exact) != reference


def feasibility(scores, sites, tolerance):
    reference, error, _ = map(sum, zip(*(value for (site, _), value in scores.items() if site in sites), strict=True))
    threshold = Fraction(1, tolerance * tolerance)
    return dict(reference=reference, error=error, pass_receiver=error <= threshold * reference)
