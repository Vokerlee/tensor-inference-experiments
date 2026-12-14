"""Independent integer audit; imports neither the candidate nor its producer."""

import argparse
from bisect import bisect_left
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess


UNIT = 1 << 300
T = UNIT >> 4
NAMES = ('e4m3fn', 'e5m2')
PROTOCOL = 'a04ca8778671c10f9dc7cf6c3384aef69f2e8ae99837b541c7bdd3ccf89b929b'


def shifted(integer, exponent):
    if exponent >= 0:
        return integer << exponent
    divisor = 1 << -exponent
    whole, remainder = divmod(integer, divisor)
    assert not remainder, 'value outside independent integer lattice'
    return whole


@lru_cache(maxsize=None)
def native(word, precision):
    assert precision in (8, 24) and type(word) is int and 0 <= word < 1 << (precision + 8)
    exponent, fraction = (word >> (precision - 1)) & 255, word & ((1 << (precision - 1)) - 1)
    assert exponent < 255, 'nonfinite native input'
    mantissa = fraction + ((1 << (precision - 1)) if exponent else 0)
    result = shifted(mantissa, 300 + (exponent - 127 if exponent else -126) - precision + 1)
    return -result if word >> (precision + 7) else result


def nearest(number, precision):
    if not number:
        return 0
    magnitude = abs(number)
    maximum = (254 << (precision - 1)) | ((1 << (precision - 1)) - 1)
    if magnitude > native(maximum, precision):
        assert magnitude < native(maximum, precision) + (native(maximum, precision) - native(maximum - 1, precision)) // 2, 'overflow'
        chosen = maximum
    else:
        lower, upper = 0, maximum
        while lower < upper:
            middle = (lower + upper) // 2
            if native(middle, precision) < magnitude:
                lower = middle + 1
            else:
                upper = middle
        chosen = min((word for word in (lower - 1, lower) if word >= 0),
                     key=lambda word: (abs(native(word, precision) - magnitude), word & 1, word))
    return chosen | (int(number < 0 and chosen != 0) << (precision + 7))


def exact_word(number, precision):
    word = nearest(number, precision)
    assert native(word, precision) == number, 'fixed source must be exactly native'
    return word


def product(left, right):
    result, remainder = divmod(left * right, UNIT)
    assert not remainder, 'product leaves fixed lattice'
    return result


def odd(number, precision):
    delta = UNIT >> (4 + precision)
    whole, remainder = divmod(number, delta)
    return number if not remainder else (2 * whole + 1) * (delta // 2)


def source_label(source, precision):
    number = odd(native(source, 8), precision)
    first = exact_word(UNIT >> (precision - 3), 8)
    outer = 0x3F80 - first + 1
    if abs(number) < UNIT >> (precision - 3):
        index = number // (UNIT >> (5 + precision)) + 255
    else:
        index = 511 + int(number < 0) * outer + (exact_word(number, 8) & 0x7FFF) - first
    return index, exact_word(number, 8)


def decode_frame(hexadecimal, precision):
    frame = bytes.fromhex(hexadecimal)
    width = 11 if precision == 8 else 13
    assert len(frame) >= 8 and list(frame[:6]) == [1, 0, precision, width, 252, 0], 'cache header'
    length = int.from_bytes(frame[6:8], 'little')
    assert length and len(frame) == 8 + (length * width + 7) // 8, 'frame length'
    payload = int.from_bytes(frame[8:], 'little')
    assert not payload >> (length * width), 'unused payload padding'
    first = exact_word(UNIT >> (precision - 3), 8)
    outer = 0x3F80 - first + 1
    result = []
    for i in range(length):
        index = (payload >> (i * width)) & ((1 << width) - 1)
        assert index < 511 + 2 * outer, 'cache label range'
        if index <= 510:
            result.append(exact_word((index - 255) * (UNIT >> (5 + precision)), 8))
        else:
            sign, offset = divmod(index - 511, outer)
            result.append(first + offset + (sign << 15))
    return result


def row(number):
    return [0, exact_word(number, 8)] + [0] * 126


def source_numbers(precision):
    delta = UNIT >> (4 + precision)
    positive = [UNIT >> 133, UNIT >> 126, delta // 2, delta,
                127 * delta // 128, 129 * delta // 128, 7 * delta // 4,
                3 * delta // 4, UNIT, 128 * delta]
    return [0] + [sign * number for number in positive for sign in (1, -1)]


def bias_numbers(precision):
    center = exact_word(T, precision)
    maximum = (254 << (precision - 1)) | ((1 << (precision - 1)) - 1)
    return [0, T, -T, native(center - 1, precision), native(center + 1, precision),
            57344 * UNIT, -57344 * UNIT, native(maximum, precision)]


def bias_row(number, precision):
    return [exact_word(57344 * UNIT, precision), exact_word(number, precision)] + [0] * 126


def replay(sources, precision, gain, biases, *, wide=False, fused=False):
    products, outputs = [], []
    for source, bias in zip(sources, biases):
        exact = product(native(source, 8), gain)
        if fused:
            outputs.append(nearest(exact + native(bias, 24), precision))
            continue
        multiplied = nearest(exact, precision)
        summed = native(multiplied, precision) + native(bias, 24 if wide else precision)
        if wide:
            summed = native(nearest(summed, 24), 24)
        products.append(multiplied)
        outputs.append(nearest(summed, precision))
    return dict(products=None if fused else products, outputs=outputs)


@lru_cache(maxsize=510)
def target_book(name, scale):
    exponent_bits, fraction_bits, bias = (4, 3, 7) if name == 'e4m3fn' else (5, 2, 15)
    maximum = native(0x7F7FFFFF, 24)
    codes = {}
    for code in range(256):
        if code == 128:
            continue
        exponent = (code >> fraction_bits) & ((1 << exponent_bits) - 1)
        fraction = code & ((1 << fraction_bits) - 1)
        if (name == 'e4m3fn' and exponent == 15 and fraction == 7) or (name == 'e5m2' and exponent == 31):
            continue
        mantissa = fraction + ((1 << fraction_bits) if exponent else 0)
        value = shifted(mantissa, 300 + (exponent - bias if exponent else 1 - bias) - fraction_bits + scale)
        value = -value if code >> 7 else value
        if abs(value) <= maximum:
            codes[value] = code
    values = tuple(sorted(codes))
    return values, codes


def actions(outputs, precision, force=False):
    numbers = [native(word, precision) for word in outputs]
    if force:
        numbers = [0 if abs(number) <= T else number for number in numbers]
    active, result = sorted(set(numbers)), {}
    for name in NAMES:
        mask, selected = 0, None
        for scale in range(-127, 128):
            values, codes = target_book(name, scale)
            decoded = {}
            for number in active:
                index = bisect_left(values, number)
                value = min((values[i] for i in (index - 1, index) if 0 <= i < len(values)),
                            key=lambda value: (abs(value - number), codes[value] & 1, codes[value]))
                decoded[number] = value
            if all(abs(number - decoded[number]) <= T for number in active):
                mask |= 1 << (scale + 127)
                if selected is None:
                    selected = dict(scale=scale, codes=[codes[decoded[number]] for number in numbers])
        result[name] = dict(mask=f'{mask:064x}', selected=selected)
    return result


def check_emission(action_sets, actual_outputs, precision):
    for name in NAMES:
        selected = action_sets[name]['selected']
        if selected is None:
            continue
        _, codes = target_book(name, selected['scale'])
        decoded = {code: value for value, code in codes.items()}
        assert len(selected['codes']) == len(actual_outputs) == 128, 'full emission shape'
        for code, output in zip(selected['codes'], actual_outputs):
            assert code in decoded and abs(decoded[code] - native(output, precision)) <= T, 'emission error'


def masks(action_sets):
    return {name: action_sets[name]['mask'] for name in NAMES}


def observation(outputs, precision):
    return [None if abs(native(word, precision)) <= T else word for word in outputs]


def check_source(actual, precision, index):
    source = row(source_numbers(precision)[index])
    assert actual['id'] == f'p{precision}-s{index:02d}' and actual['precision'] == precision and actual['epoch'] == 0
    assert actual['source'] == source, 'frozen source differs'
    represented = decode_frame(actual['frame'], precision)
    assert represented == [exact_word(odd(native(word, 8), precision), 8) for word in source], 'label/source binding'
    return source, represented


def check_record(actual, source, identifier, exponent, slot):
    precision = source['precision']
    original_words, represented_words = check_source(source, precision, int(source['id'].split('-s')[1]))
    biases = bias_row(bias_numbers(precision)[slot], precision)
    gain = UNIT >> -exponent
    original = replay(original_words, precision, gain, biases)
    represented = replay(represented_words, precision, gain, biases)
    assert actual['original']['products'] == original['products'] and actual['represented']['products'] == represented['products'], 'native product'
    assert actual['original']['outputs'] == original['outputs'] and actual['represented']['outputs'] == represented['outputs'], 'native result'
    left, right = actions(original['outputs'], precision), actions(represented['outputs'], precision, True)
    expected = dict(id=identifier, source_id=source['id'], precision=precision, gain_exponent=exponent,
                    bias_slot=slot, biases=biases, original=original, represented=represented,
                    original_actions=left, represented_actions=right)
    assert actual == expected, 'complete trajectory/action record'
    assert observation(original['outputs'], precision) == observation(represented['outputs'], precision), 'H observation'
    assert masks(left) == masks(right), 'common action mismatch'
    check_emission(left, original['outputs'], precision)
    check_emission(right, original['outputs'], precision)
    return dict(id=identifier, original=original, represented=represented,
                original_masks=masks(left), represented_masks=masks(right))


def check_controls(records):
    delta = UNIT >> 12
    x = shifted(129, 300 - 38)
    specs = [
        ('nearest', 129 * delta // 128, UNIT, T, 8, 'nearest'),
        ('above-gain', 127 * delta // 128, 2 * UNIT, T, 8, 'rto'),
        ('nonpot-gain', 7 * delta // 4, 5 * UNIT // 8, T, 8, 'rto'),
        ('wide-bias', 7 * delta // 8, UNIT, T + delta // 4, 8, 'wide-bias'),
        ('wrong-receiver', UNIT >> 13, UNIT, T, 8, 'wrong-receiver'),
        ('coarser-left', 127 * delta // 128, UNIT, T, 8, 'coarser'),
        ('coarser-right', 129 * delta // 128, UNIT, T, 8, 'coarser'),
        ('normal-fma', x, UNIT - (UNIT >> 24), -(x - (UNIT >> 54)), 24, 'fused'),
    ]
    assert len(records) == len(specs)
    oracle = []
    for actual, (name, number, gain, bias, initial, kind) in zip(records, specs):
        source = row(number)
        alternate = [exact_word(odd(native(word, 8), initial), 8) for word in source]
        original_p, alternate_p = initial, initial
        if kind == 'nearest':
            quantum = delta // 2
            whole, tail = divmod(number, quantum)
            whole += 2 * tail > quantum or (2 * tail == quantum and whole & 1)
            alternate = row(whole * quantum)
        if kind == 'coarser':
            whole, tail = divmod(number, 2 * delta)
            alternate = row(number if not tail else (2 * whole + 1) * delta)
        if kind == 'wrong-receiver':
            original_p, alternate_p, alternate = 24, 8, source
        if kind == 'fused':
            alternate = source
        wide = kind == 'wide-bias'
        original_bias, alternate_bias = bias_row(bias, 24 if wide else original_p), bias_row(bias, 24 if wide else alternate_p)
        original = replay(source, original_p, gain, original_bias, wide=wide)
        represented = replay(alternate, alternate_p, gain, alternate_bias, wide=wide, fused=kind == 'fused')
        left, right = actions(original['outputs'], original_p), actions(represented['outputs'], alternate_p, True)
        from math import gcd
        divisor = gcd(abs(gain), UNIT)
        expected = dict(name=name, alternative=kind, source=source, alternate_source=alternate,
                        original_precision=original_p, alternate_precision=alternate_p,
                        gain=[gain // divisor, UNIT // divisor], original_bias=original_bias,
                        alternate_bias=alternate_bias, original=original, represented=represented,
                        safe_runtime_refused=None if kind in ('nearest', 'coarser') else True,
                        original_actions=left, represented_actions=right)
        assert actual == expected, 'control differs from independent frozen arithmetic'
        check_emission(left, original['outputs'], original_p)
        check_emission(right, represented['outputs'], alternate_p)
        oracle.append(dict(name=name, original=original, represented=represented,
                           original_masks=masks(left), represented_masks=masks(right)))
    for index in (0, 1, 2, 3, 4, 6):
        assert oracle[index]['original_masks']['e4m3fn'] != oracle[index]['represented_masks']['e4m3fn'], 'missing forbidden-context witness'
    assert records[5]['alternate_source'] == records[6]['alternate_source'], 'coarser source collision'
    assert oracle[7]['original']['outputs'][1] == 0
    assert native(oracle[7]['represented']['outputs'][1], 24) == shifted(127, 300 - 62)
    assert oracle[7]['original_masks'] == oracle[7]['represented_masks'], 'FMA common-action control'
    return oracle


def lossless_frame(hexadecimal):
    data = bytes.fromhex(hexadecimal)
    mode, length = data[0], int.from_bytes(data[1:3], 'little')
    if mode == 0:
        assert len(data) == 3 + 2 * length
        return [int.from_bytes(data[3 + 2 * i:5 + 2 * i], 'little') for i in range(length)]
    if mode == 1:
        width, base, start = data[3], int.from_bytes(data[4:6], 'little'), 6
        assert width <= 16
        palette = None
    else:
        assert mode == 2
        count = int.from_bytes(data[3:5], 'little')
        assert count
        palette = [int.from_bytes(data[5 + 2 * i:7 + 2 * i], 'little') for i in range(count)]
        width, start, base = (count - 1).bit_length(), 5 + 2 * count, 0
    assert len(data) == start + (length * width + 7) // 8
    packed = int.from_bytes(data[start:], 'little')
    indices = [(packed >> (i * width)) & ((1 << width) - 1) for i in range(length)]
    return [palette[index] if palette is not None else base + index for index in indices]


def audit(directory):
    report = json.loads((directory / 'report.json').read_text())
    assert report['status'] == 'complete' and report['protocol_sha256'] == PROTOCOL
    root = Path(__file__).resolve().parents[1]
    assert report['source_revision'] == subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    assert len(report['source_files']) == 11
    for path, digest in report['source_files'].items():
        assert sha256((root / path).read_bytes()).hexdigest() == digest
    images = {8: set(), 24: set()}
    all_words = list(range(0x3F81)) + [word | 0x8000 for word in range(1, 0x3F81)]
    with (directory / 'source-map.jsonl').open() as stream:
        for word in all_words:
            actual = json.loads(next(stream))
            expected = [word]
            for precision in (8, 24):
                index, represented = source_label(word, precision)
                expected += [index, represented]
                images[precision].add(index)
            assert actual == expected, 'complete source map'
        assert not stream.read(), 'extra source map rows'
    assert [len(images[p]) for p in (8, 24)] == [1793, 5889]
    sources = json.loads((directory / 'sources.json').read_text())
    assert len(sources) == 42
    for actual, (precision, index) in zip(sources, ((p, i) for p in (8, 24) for i in range(21))):
        check_source(actual, precision, index)
    oracle_rows, count, changed, first = [], 0, 0, None
    with (directory / 'trajectories.jsonl').open() as stream:
        for source in sources:
            for exponent in (0, -1, -20, -126):
                for slot in range(8):
                    actual = json.loads(next(stream))
                    if first is None:
                        first = deepcopy(actual)
                    oracle = check_record(actual, source, count, exponent, slot)
                    oracle_rows.append(oracle)
                    changed += sum(a != b for a, b in zip(oracle['original']['outputs'], oracle['represented']['outputs']))
                    count += 1
        assert not stream.read(), 'extra trajectory rows'
    oracle_controls = check_controls(json.loads((directory / 'controls.json').read_text()))
    wire = json.loads((directory / 'wire-controls.json').read_text())
    expected_sources = [[0] * 128, [0x3F80, 0xBF80] * 64,
                        [((251 * i) % 0x3F81) | ((i & 1) << 15) for i in range(128)]]
    assert [item['name'] for item in wire] == ['zero', 'signs', 'dispersed']
    for actual, expected in zip(wire, expected_sources):
        assert actual['source'] == expected
        assert all(lossless_frame(frame) == expected for frame in actual['exact_frames'])
        sizes = [len(bytes.fromhex(frame)) for frame in actual['exact_frames']]
        assert actual['selected_exact'] == min(range(3), key=lambda mode: (sizes[mode], mode))
        for precision in (8, 24):
            assert decode_frame(actual['rto_frames'][str(precision)], precision) == [source_label(word, precision)[1] for word in expected]
        assert actual['bounded_lossless_payload_bytes'] == 240 and actual['identity_epoch_descriptors_external'] is True
    faults = []
    for name in ('label', 'header', 'product', 'result', 'mask', 'emission'):
        source, damaged = deepcopy(sources[0]), deepcopy(first)
        if name in ('label', 'header'):
            frame = bytearray.fromhex(source['frame'])
            frame[8 if name == 'label' else 4] ^= 1
            source['frame'] = frame.hex()
        elif name == 'product':
            damaged['represented']['products'][1] ^= 1
        elif name == 'result':
            damaged['original']['outputs'][1] ^= 1
        elif name == 'mask':
            old = damaged['represented_actions']['e4m3fn']['mask']
            damaged['represented_actions']['e4m3fn']['mask'] = f'{int(old, 16) ^ 1:064x}'
        else:
            damaged['represented_actions']['e4m3fn']['selected']['codes'][1] = 1
        try:
            check_record(damaged, source, 0, 0, 0)
        except (AssertionError, ValueError, IndexError) as error:
            faults.append(dict(name=name, rejected=True, reason=str(error)))
        else:
            raise AssertionError('auditor accepted prescribed fault: ' + name)
    assert count == 1344 and report['trajectories'] == count and report['source_words'] == len(all_words)
    assert report['native_output_word_changes'] == changed
    assert report['action_queries'] == count * 2 * 2 * 255
    assert report['source_rows'] == 42 and report['control_traces'] == 8 and report['wire_examples'] == 3
    assert report['image_states'] == {'8': 1793, '24': 5889}
    assert report['target_kernel_invoked'] is False and report['target_cycles'] is report['target_energy'] is None
    result = dict(status='passed', source_words=len(all_words), trajectories=count,
                  native_output_word_changes=changed, faults=faults, oracle_rows=oracle_rows,
                  oracle_controls=oracle_controls, source_files=report['source_files'], protocol_sha256=PROTOCOL)
    (directory / 'oracle-audit.json').write_text(json.dumps(result, separators=(',', ':')) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ('oracle_rows', 'oracle_controls')}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    audit(parser.parse_args().directory)


if __name__ == '__main__':
    main()
