"""Physical preparation orientations and explicitly consumed fresh-bank pools.

R^T W streams probe directions as M rows; W^T R pads them as N columns.
Future banks must remain numerically unexposed until their own invocation.
These are scheduling scenarios, not a native causal-isolation implementation.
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
    variants = [
        ('row_issue_only', 'row', 1, 1, False),
        ('fresh_row_array', 'row', 1, 1, True),
        ('fresh_column_array', 'column', 1, 1, True),
        ('sealed_column_pool_two_visits', 'column', pool, 2, True),
        ('sealed_column_pool_one_visit', 'column', pool, 1, True),
        ('sealed_row_pool_two_visits', 'row', pool, 2, True),
    ]
    result = []
    for name, orientation, pack, visits, pay_program in variants:
        preparations = math.ceil(visits / pack)
        if orientation == 'row':
            issues = preparations * pack * directions * panels * kh
            rhs_bytes = 2 * panels * 128 * kh * 128
            reservation = 4 * pack * directions * kh * 128
        else:
            output_panels = math.ceil(pack * directions / 128)
            issues = preparations * k * panels * output_panels
            rhs_bytes = 2 * panels * 128 * output_panels * 128
            reservation = 4 * k * output_panels * 128
        fraction = issues / (visits * baseline)
        program = preparations * rhs_bytes / (visits * groups) if pay_program else 0.
        result.append(dict(name=name, orientation=orientation,
            preparation_fraction=fraction, additional_program_bytes_per_group=program,
            packed_banks=pack, consumed_visits=visits, preparation_passes=preparations,
            preparation_issues=issues, preparation_lhs_bytes=issues * 256,
            preparation_fp32_return_bytes=issues * 512,
            encoded_bank_bytes=encoded, pending_bank_bytes=(pack - 1) * encoded,
            prepared_result_reservation_bytes=reservation,
            last_unused_banks=preparations * pack - visits,
            scope=('Row-oriented physical issues; prep RHS program omitted' if not pay_program else
                   'Full BF16 K128/N128; sealed independent banks consumed at most once')))
    return result
