"""Measure the cost of certifying LTX panels without signed Conv3D responses."""

import argparse
from pathlib import Path

import numpy as np

from array_evidence_audit import round_bf16
from ltx_native_silu_order import MASKS, PANEL
from ltx_silu_conv_precision_transfer import run_studies, windows
from ltx_spatial_precision_masks import Field


CAPS = (1536, 1664)
BATCH = 16


def coefficients(kernel):
    weights = kernel.reshape(-1, PANEL * 27, PANEL)[:MASKS.shape[1]]
    gram = weights.transpose(0, 2, 1) @ weights
    # Uniformly inflate coefficients to enclose the nonnegative BF16-weight
    # Gram trace and absolute row sums evaluated in FP64 for this archive.
    absolute_gram = np.abs(weights).transpose(0, 2, 1) @ np.abs(weights)
    error = 1e-10 * absolute_gram
    upper_gram = np.abs(gram) + error
    diagonal = np.sqrt(np.max(np.sum(upper_gram, axis=-1), axis=-1))
    independent = np.outer(diagonal, diagonal)
    trace = np.einsum("iab,jab->ij", gram, gram)
    trace_error = 1e-9 * np.einsum("iab,jab->ij", upper_gram, upper_gram)
    overlap = np.sqrt(np.maximum(0, trace + trace_error))
    coupled = np.minimum(independent, overlap)
    np.fill_diagonal(coupled, diagonal**2)
    pairs = []
    remaining = set(range(len(weights)))
    while len(remaining) > 1:
        i, j = min(((i, j) for i in remaining for j in remaining if i < j),
                   key=lambda pair: (coupled[pair] / independent[pair], pair))
        pairs.append((i, j))
        remaining -= {i, j}
    groups = [*pairs, *((i,) for i in sorted(remaining))]
    return weights, diagonal, coupled, groups


def lengths(values):
    return np.linalg.norm(values, axis=-1)


def compare(resolution, cut, menus, source, inverses, gain, shift, native, kernel, bias, wide, profile):
    del source
    field = Field(menus, inverses, gain, shift, native, kernel, bias, wide, profile)
    region = np.ones(native.shape[:-1], dtype=bool)
    ids = field.eligible(region, CAPS[-1])
    weights, diagonal, coupled, groups = coefficients(kernel)
    radius = []
    shifts = []
    for weight, panel in zip(weights, field.deltas, strict=True):
        inputs = [windows(delta) for delta in panel]
        radius.append(np.stack([lengths(value) for value in inputs]))
        shifts.append(np.stack([value @ weight for value in inputs]))
    radius = np.stack(radius)
    shifts = np.stack(shifts)
    target = field.target
    limit = np.sqrt(field.limit_squared * PANEL)
    peak = field.peak.max(axis=0)
    ticks = field.ticks.max(axis=0)
    outcomes = {str(cap): dict() for cap in CAPS}
    winning = {str(cap): dict() for cap in CAPS}
    signs = dict(rows=0, cancellation=0, reinforcement=0, pre_round_pass=0, bf16_pass=0,
                 pre_round_only=0, bf16_only=0)
    diagonal_index = np.arange(len(weights))
    accepted = []
    column_norms = np.sqrt(np.sum(weights**2, axis=1)) * (1 + 1e-10)
    float32_unit = 2**-24
    baseline_rounding = lengths(wide - target)
    for start in range(0, len(ids), BATCH):
        index = ids[start:start + BATCH]
        modes = MASKS[index].T
        x = radius[diagonal_index[:, None], modes].transpose(1, 2, 0)
        signed = shifts[diagonal_index[:, None], modes]
        exact = signed.sum(axis=0)
        exact_norm = lengths(exact)
        energy = (lengths(signed)**2).sum(axis=0)
        cross = exact_norm**2 - energy
        low = round_bf16(wide + exact - field.guard).astype(np.float64) - target
        high = round_bf16(wide + exact + field.guard).astype(np.float64) - target
        possible = lengths(np.maximum(0, np.maximum(low, -high))) <= limit
        certain = lengths(np.maximum(np.abs(low), np.abs(high))) <= limit
        for position in np.flatnonzero(possible.all(axis=-1) & ~certain.all(axis=-1)):
            direct = field.direct((region,), (index[position],))
            possible[position] = certain[position] = direct["receiver_fail"] == 0
        pre = exact_norm <= limit
        joint_valid = certain.all(axis=-1)
        accepted.extend(map(int, index[joint_valid]))
        chose = joint_valid[:, None]
        signs["rows"] += int(np.broadcast_to(chose, certain.shape).sum())
        signs["cancellation"] += int(((cross < -1e-12) & chose).sum())
        signs["reinforcement"] += int(((cross > 1e-12) & chose).sum())
        signs["pre_round_pass"] += int(pre.all(axis=-1).sum())
        signs["bf16_pass"] += int(joint_valid.sum())
        signs["pre_round_only"] += int((pre.all(axis=-1) & ~joint_valid).sum())
        signs["bf16_only"] += int((~pre.all(axis=-1) & joint_valid).sum())

        independent = x @ diagonal
        paired = sum(np.sqrt(np.einsum("...i,ij,...j->...", x[..., list(g)],
                                      coupled[np.ix_(g, g)], x[..., list(g)])) for g in groups)
        full = np.sqrt(np.einsum("...i,ij,...j->...", x, coupled, x))
        signed_panels = lengths(signed).sum(axis=0)
        signed_pairs = sum(lengths(signed[list(group)].sum(axis=0)) for group in groups)
        for bound in (independent, paired, full, signed_panels, signed_pairs):
            assert np.all(exact_norm <= bound * (1 + 1e-10) + 1e-12)
        # Archived wide output supplies an optimistic rounding guard. The
        # exponents come from the largest possible magnitude per coordinate,
        # including the float32 cast before BF16 nearest-even conversion.
        extent = (x @ column_norms) * (1 + 1e-12)
        def certified(bound):
            radius = np.minimum(extent, bound[..., None] * (1 + 1e-12))
            radius += field.guard
            magnitude = np.abs(wide) + radius
            fp32_round = magnitude * float32_unit + 2**-150
            exponent = np.frexp(magnitude + fp32_round)[1]
            bf16_round = np.ldexp(1.0, np.maximum(exponent - 9, -134))
            norm_bound = bound + lengths(field.guard) + lengths(fp32_round + bf16_round) + baseline_rounding
            low = round_bf16(wide - radius).astype(np.float64) - target
            high = round_bf16(wide + radius).astype(np.float64) - target
            interval_bound = lengths(np.maximum(np.abs(low), np.abs(high)))
            return (np.minimum(norm_bound, interval_bound) <= limit).all(axis=-1)

        tests = dict(eligible=np.ones(len(index), dtype=bool), bf16=joint_valid,
                     exact_pre=pre.all(axis=-1), panel_responses_pre=(signed_panels <= limit).all(axis=-1),
                     paired_responses_pre=(signed_pairs <= limit).all(axis=-1))
        for name, bound in (("independent", independent), ("paired", paired), ("full", full)):
            tests[name + "_pre"] = (bound <= limit).all(axis=-1)
            tests[name + "_bf16"] = certified(bound)
            assert np.all(~tests[name + "_bf16"] | joint_valid)
        for cap in CAPS:
            key = str(cap)
            for name, test in tests.items():
                legal = index[test & (peak[index] <= cap)]
                outcomes[key][name] = outcomes[key].get(name, 0) + len(legal)
                if len(legal):
                    best = min((int(ticks[i]), int(peak[i]), int(i)) for i in legal)
                    winning[key][name] = min(winning[key].get(name, best), best)
    print(resolution, cut["name"], outcomes, flush=True)
    return dict(groups=groups, counts=outcomes, best_tick_peak_id=winning, signs=signs, accepted=accepted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run_studies(parser.parse_args().output, experiment=compare)


if __name__ == "__main__":
    main()
