"""Explicit static-plan comparisons and declared native source-storage records.

This is a finite falsification harness, not a hardware timing/energy model.
Integer storage and the proposed ABI do not imply integer MAC support.
"""

from collections import defaultdict
from itertools import product
import struct


def fp32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def word32(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def from_word32(word):
    return struct.unpack('<f', struct.pack('<I', word))[0]


def bf16_word(value):
    bits = word32(value)
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16


def from_bf16(word):
    return from_word32(word << 16)


def native_case(codec, filler, phases):
    if codec not in ('symmetric8', 'zero-point8') or filler not in ('ones', 'zeros'):
        raise ValueError('Declared codec/filler required')
    if len(phases) not in (1, 2) or any(type(u) is not int or u not in (0, 1) for u in phases):
        raise ValueError('One/two binary phase cells required')
    source = [v for u in phases for v in ([63.75 if u else 63.5] +
                                        [1.0 if filler == 'ones' else 0.0] * 255)]
    quotient = max(source) / (127 if codec == 'symmetric8' else 255)
    step = fp32(quotient)
    if step < quotient:
        step = from_word32(word32(step) + 1)
    center = 128 if codec == 'zero-point8' else 0
    unsigned = [round(fp32(x / step)) for x in source]
    if center:
        unsigned = [min(255, max(0, q)) for q in unsigned]
    codes = [q - center for q in unsigned]
    assert all(-128 <= q <= 127 for q in codes)
    decoded = [bf16_word(fp32((q + center) * step)) for q in codes]
    original = list(map(bf16_word, source))
    error = max(abs(from_bf16(a) - from_bf16(b)) for a, b in zip(original, decoded, strict=True))
    return dict(codec=codec, filler=filler, phases=list(phases), source_words=original,
                codes=codes, decoded_words=decoded, step_word=word32(step), error=error)


def guarded_record(native, epsilon):
    if epsilon < 0:
        raise ValueError('Nonnegative source tolerance required')
    failed = native['error'] > epsilon
    mode = 1 if failed else (0 if native['codec'] == 'symmetric8' else 2)
    step = 1.0 if failed else from_word32(native['step_word'])
    payload = struct.pack('<' + ('H' if failed else 'b') * len(native['codes']),
                          *(native['source_words'] if failed else native['codes']))
    record = struct.pack('<Bf11x', mode, step) + payload
    return dict(failed=failed, mode=mode, bytes=len(record), record_hex=record.hex(),
                final_words=native['source_words'] if failed else native['decoded_words'])


def validate_plans(items, plans, count):
    if type(count) is not int or count < 1 or len(plans) != 2:
        raise ValueError('Two complete plans and positive source count required')
    keys = [(r['window'], r['position']) for r in items]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate source occurrence')
    for item in items:
        cells = item['cells']
        if len(cells) not in (1, 2) or len(set(cells)) != len(cells):
            raise ValueError('One/two distinct source cells required')
        if any(type(x) is not int or not 0 <= x < count for x in cells):
            raise ValueError('Source ID outside source extent')
    for plan in plans:
        if len(plan) != len(items) or [(p['window'], p['position']) for p in plan] != keys:
            raise ValueError('Plans must cover every occurrence once in source order')
        for item, action in zip(items, plan, strict=True):
            if type(action['merge']) is not bool or (len(item['cells']) == 1 and action['merge']):
                raise ValueError('Boolean pair action and unsplit single tail required')


def local_cost(cells, merge, costs):
    groups = [tuple(cells)] if merge or len(cells) == 1 else [(u,) for u in cells]
    return sum(costs[group] for group in groups), groups


def compile_plans(items, plans, costs, count):
    """Compile arbitrary supplied local costs, without a codec/cycle formula."""
    validate_plans(items, plans, count)
    required = [(u,) for u in (0, 1)] + list(product((0, 1), repeat=2))
    if set(costs) != set(required) or any(type(v) is not int or v < 0 for v in costs.values()):
        raise ValueError('Complete nonnegative integer local record table required')
    constant, unary, pairs = 0, defaultdict(int), defaultdict(int)
    independent = [0, 0]
    for item, a, b in zip(items, *plans, strict=True):
        arity = len(item['cells'])
        values = {u: local_cost(u, a['merge'], costs)[0] - local_cost(u, b['merge'], costs)[0]
                  for u in product((0, 1), repeat=arity)}
        independent[0] += min(values.values())
        independent[1] += max(values.values())
        zero = (0,) * arity
        constant += values[zero]
        if arity == 1:
            unary[item['cells'][0]] += values[(1,)] - values[zero]
        else:
            i, j = item['cells']
            unary[i] += values[(1, 0)] - values[zero]
            unary[j] += values[(0, 1)] - values[zero]
            pairs[tuple(sorted((i, j)))] += values[(1, 1)] - values[(1, 0)] - values[(0, 1)] + values[zero]
    return dict(constant=constant, unary=[[i, w] for i, w in sorted(unary.items()) if w],
                pairs=[[i, j, w] for (i, j), w in sorted(pairs.items()) if w], independent=independent)


def polynomial(compiled, phases):
    return (compiled['constant'] + sum(w * phases[i] for i, w in compiled['unary']) +
            sum(w * phases[i] * phases[j] for i, j, w in compiled['pairs']))


def small_support_range(compiled, count, cap=12):
    support = sorted({i for i, _ in compiled['unary']} |
                     {i for a, b, _ in compiled['pairs'] for i in (a, b)})
    if len(support) > cap:
        return None
    endpoints, witnesses = [None, None], [None, None]
    for bits in product((0, 1), repeat=len(support)):
        phases = [0] * count
        for i, bit in zip(support, bits, strict=True):
            phases[i] = bit
        value = polynomial(compiled, phases)
        for side in (0, 1):
            if endpoints[side] is None or (value < endpoints[side] if side == 0 else value > endpoints[side]):
                endpoints[side], witnesses[side] = value, phases
    return dict(support=support, interval=endpoints, witnesses=witnesses,
                independent_endpoints_attained=[a == b for a, b in zip(endpoints, compiled['independent'], strict=True)])


def profile(items, plans, costs, phases):
    validate_plans(items, plans, len(phases))
    if any(type(u) is not int or u not in (0, 1) for u in phases):
        raise ValueError('One phase per source cell required')
    totals, actions = [0, 0], []
    for item, a, b in zip(items, *plans, strict=True):
        cells = [phases[i] for i in item['cells']]
        row = []
        for side, action in enumerate((a, b)):
            cost, groups = local_cost(cells, action['merge'], costs)
            totals[side] += cost
            row.append([list(g) for g in groups])
        actions.append(row)
    return dict(bytes=totals, difference=totals[0] - totals[1], actions=actions)


def reduction(row_words, column_words, order):
    if len(row_words) != 128 or len(column_words) != 128 or order not in ('H', 'L'):
        raise ValueError('Declared BF16 K128 dot and reduction order required')
    products = [fp32(from_bf16(a) * from_bf16(b)) for a, b in zip(row_words, column_words, strict=True)]
    partials = []
    if order == 'H':
        level = products
        while len(level) > 1:
            level = [fp32(level[i] + level[i + 1]) for i in range(0, len(level), 2)]
            partials.append(list(map(word32, level)))
        result = level[0]
    else:
        result = products[0]
        for value in products[1:]:
            result = fp32(result + value)
            partials.append(word32(result))
    return dict(products=list(map(word32, products)), partials=partials,
                output_word=word32(result), bf16_word=bf16_word(result))
