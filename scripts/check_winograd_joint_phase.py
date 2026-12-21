"""Check reachable phases of the scaled integer F(2,3) inverse."""

import argparse
from itertools import product
import json
from pathlib import Path

from check_paired_winograd_tile import (
    CHANNELS, OUTPUTS, PLANES, RETURN_DELAY, SCALED_WEIGHT_TRANSFORM,
    SOURCE_TRANSFORM, check_calendar, examples, inverse, issue_forms, output_column,
    transform,
)
from check_shared_dyadic_error import rounded
from check_winograd_phase_return import INCOMING, ISSUE_TICKS, fp32


CENTER = (0, 1, 1, 0)
MIDDLE = (1, 1)
C = ((1, 1, 1),)
LEFT = ((0, 0, 1),)
RIGHT = ((3, 2, 1),)
INNER = ((1, 0, 1), (1, 1, -1))
SINGLE_FORMS = [(((p, 1),), output_column(*p)) for p in PLANES]
FORMS = issue_forms()


def describe(weights):
    """Expand raw impulse terms into their actual paired-plane values."""
    source = []
    filters = []
    for u, v, s, t, amplitude in weights:
        patch = [[0] * 4 for _ in range(4)]
        kernel = [[0] * 3 for _ in range(3)]
        patch[u][v] = amplitude
        kernel[s][t] = 1
        source.append(transform(patch, SOURCE_TRANSFORM))
        filters.append(transform(kernel, SCALED_WEIGHT_TRANSFORM))
    return {p: sum(a[p] * b[p] for a, b in zip(source, filters, strict=True))
            for p in PLANES}


def outer_terms(row, column, scale=1):
    return [(u, v, s, t, a * b * scale) for u, s, a in row for v, t, b in column]


def residue_signature(planes):
    z = planes[(1, 1)] % 4
    rows = []
    cols = []
    for i in range(4):
        row = (planes[i, 1] - z * CENTER[i]) % 4
        col = (planes[1, i] - z * CENTER[i]) % 4
        assert row in (0, 2) and col in (0, 2)
        rows.append(row // 2)
        cols.append(col // 2)
    assert rows[1] == cols[1] == 0
    assert all(planes[i, j] % 4 ==
               (z * CENTER[i] * CENTER[j] + 2 * rows[i] * CENTER[j] +
                2 * CENTER[i] * cols[j]) % 4 for i, j in PLANES)
    return z, tuple(rows), tuple(cols)


def paired_returns(planes):
    return tuple(sum(sign * planes[p] for p, sign in operands) for operands, _ in FORMS)


def outputs(forms, words):
    return tuple(result[0] for result in inverse(forms, [[word] for word in words]))


def separate_reference(planes):
    return outputs(SINGLE_FORMS, [rounded(planes[p], 2) for p in PLANES])


def decode_correction(s0, s1, s2, top, phase):
    # The low bit of z = p11 is the low bit of s1 = p10 + p11.
    if not s1 % 2:
        return None, 0
    z = 1 + 2 * phase
    y_delta = (s2 - s1) % 4
    x_delta = (top - s0 - z) % 4
    assert y_delta in (0, 2) and x_delta in (0, 2)
    return y_delta + x_delta // 2, -4 if phase == 0 else 4


def tag_middle_return(pairs, phase):
    packed = 2 * pairs[1] + phase
    assert fp32(packed) == packed
    decoded, delivered_phase = divmod(int(fp32(packed)), 2)
    assert (decoded, delivered_phase) == (pairs[1], phase)
    return delivered_phase


def correction_check(planes):
    paired = paired_returns(planes)
    phase = tag_middle_return(paired, (planes[1, 1] % 4) // 2)
    unrounded = list(outputs(FORMS, paired))
    corner, delta = decode_correction(*paired[:4], phase)
    if corner is not None:
        unrounded[corner] += delta
    assert tuple(unrounded) == separate_reference(planes)
    return corner


def check_reachable():
    # One-channel input/kernel impulses span the residue lattice.
    assert sum(1 for _ in product(range(4), range(4), range(3), range(3))) == 144
    for term in product(range(4), range(4), range(3), range(3)):
        residue_signature(describe([(*term, 1)]))
    signatures = set()
    generator_terms = [outer_terms(q, C) for q in (LEFT, INNER, RIGHT)]
    generator_terms += [outer_terms(C, q) for q in (LEFT, INNER, RIGHT)]
    max_channels = 0
    for z, *flags in product(range(4), *([range(2)] * 6)):
        terms = outer_terms(C, C, z) if z else []
        terms += [term for flag, block in zip(flags, generator_terms, strict=True)
                  if flag for term in block]
        max_channels = max(max_channels, len(terms))
        planes = describe(terms)
        signatures.add(residue_signature(planes))
        correction_check(planes)
    assert len(signatures) == 256 and max_channels <= CHANNELS
    return dict(raw_generators=144, reachable_residues=len(signatures),
                channels_for_representatives=max_channels)


def check_collision():
    source_a = outer_terms(C, C)
    source_b = (source_a + outer_terms(C, LEFT, -1) + outer_terms(C, C) +
                outer_terms(C, ((1, 0, 1),)) + outer_terms(C, RIGHT, -1))
    # Keep every filter fixed. Zero the additional source channels for A.
    source_a_with_fixed_filters = [(u, v, s, t, 0 if i else amp)
                 for i, (u, v, s, t, amp) in enumerate(source_b)]
    planes_a, planes_b = describe(source_a_with_fixed_filters), describe(source_b)
    returns = paired_returns(planes_a)
    assert returns == paired_returns(planes_b)
    rounded_a, rounded_b = separate_reference(planes_a), separate_reference(planes_b)
    assert rounded_a == (0, 0, 0, 0) and rounded_b == (4, 4, 0, 0)
    return dict(fixed_filter_impulses=source_b, sources_a=source_a_with_fixed_filters,
                equal_paired_returns=returns, rounded_a=rounded_a, rounded_b=rounded_b)


def check_complete_tiles():
    counts = [0] * 5
    names = []
    for name, patches, filters in examples():
        source = [transform(patch, SOURCE_TRANSFORM) for patch in patches]
        for lane in filters:
            weights = [transform(kernel, SCALED_WEIGHT_TRANSFORM) for kernel in lane]
            planes = {p: sum(a[p] * b[p] for a, b in zip(source, weights, strict=True))
                      for p in PLANES}
            residue_signature(planes)
            corner = correction_check(planes)
            counts[4 if corner is None else corner] += 1
        names.append(name)
    assert sum(counts) == 4 * OUTPUTS
    return dict(tiles=names, corrected_by_corner=counts[:4], even_with_no_correction=counts[4])


def check_phase_timing():
    original = check_calendar(FORMS, INCOMING, 0)
    tagged_form = sorted(FORMS[1][0], key=lambda item: item[0] != MIDDLE)
    assert tagged_form[0] == (MIDDLE, 1)
    assert all(max(p) < 3 for p, _ in tagged_form)
    releases = [t + RETURN_DELAY for t in ISSUE_TICKS[:4]]
    updates = original["output_ready_relative_ticks"]
    assert releases == [3, 4, 5, 6] and min(updates) == 7
    assert 2 * (256 * 127**2) + 1 < 1 << 23
    return dict(phase_and_low_bits_releases=releases, last_corner_updates=updates,
                minimum_decode_window=min(updates) - max(releases),
                local_metadata_bits_per_lane=5, local_metadata_bytes=5 * OUTPUTS // 8,
                inherited_period=original["period"], inherited_issues=original["issues"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = dict(reachability=check_reachable(), same_return_collision=check_collision(),
                complete_tiles=check_complete_tiles(), timing=check_phase_timing())
    print(data)
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
