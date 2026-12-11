"""Physical preparation tiles and explicitly consumed fresh-bank pools.

A future bank must remain numerically unexposed until its own invocation.
Pooling is a conditional scheduling scenario, not a proof of causal runtime
isolation, a free leftover bank or a completed native implementation.
"""

import math


def preparation_profiles(shape, full_rows, *, directions=63, planes=2):
    m, k, n = shape
    scope = full_rows or m
    if scope % m or min(shape) < 1:
        raise ValueError('Positive shapes and whole equal-sized groups required')
    if planes * directions > 128 or directions < 1:
        raise ValueError('The declared direct observation must fit one N128 tile')
    groups = scope // m
    kh, panels = math.ceil(k / 128), math.ceil(n / 128)
    pool = 128 // directions
    baseline = scope * kh * panels
    encoded = 2 * k * planes * directions
    variants = [('nominal_floor', 0, 0), ('fresh_array', 1, 1),
                ('sealed_pool_two_visits', pool, 2), ('sealed_pool_one_visit', pool, 1)]
    result = []
    for name, pack, visits in variants:
        if not pack:
            fraction = directions / scope
            programs = 0.
            preparations = issues = lhs_bytes = returns = 0
        else:
            preparations = math.ceil(visits / pack)
            output_panels = math.ceil(pack * directions / 128)
            issues = preparations * k * panels * output_panels
            fraction = issues / (visits * baseline)
            programs = preparations * 2 * panels * 128 * output_panels * 128 / (visits * groups)
            lhs_bytes = issues * 256
            returns = issues * 512
        result.append(dict(name=name, preparation_fraction=fraction,
            additional_program_bytes_per_group=programs, packed_banks=pack,
            consumed_visits=visits, preparation_passes=preparations,
            preparation_issues=issues, preparation_lhs_bytes=lhs_bytes,
            preparation_fp32_return_bytes=returns,
            encoded_bank_bytes=encoded, pending_bank_bytes=max(0, pack - 1) * encoded,
            prepared_result_reservation_bytes=(4 * k * math.ceil(pack * directions / 128) * 128 if pack else 0),
            last_unused_banks=max(0, preparations * pack - visits),
            scope=('Mathematical preparation floor only' if not pack else
                   'Full BF16 K128/N128 preparation; sealed independent banks consumed at most once')))
    return result
