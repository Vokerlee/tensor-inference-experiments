"""An exact digit implementation of F(2,3) on up to three axes.

Every call to the matrix stage has signed integer inputs. Only the dot
products are counted as matrix issues. Weight scales at the endpoint
coordinates are removed before the inverse.
"""
from itertools import product


BT = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, 0, -1))
G = ((1, 0, 0), (1, 1, 1), (1, -1, 1), (0, 0, 1))


def grid(length, dims):
    return product(range(length), repeat=dims)


def tensor_transform(data, dims, coefficients):
    current = data
    for axis in range(dims):
        after = {}
        for prefix, suffix in product(grid(4, axis), grid(len(coefficients[0]), dims - axis - 1)):
            for out, row in enumerate(coefficients):
                after[prefix + (out,) + suffix] = sum(
                    v * current[prefix + (i,) + suffix] for i, v in enumerate(row) if v)
        current = after
    return current


def inverse(data, dims):
    current = data
    peak = 0
    for axis in range(dims):
        after = {}
        for prefix, suffix in product(grid(2, axis), grid(4, dims - axis - 1)):
            a, b, c, d = (current[prefix + (i,) + suffix] for i in range(4))
            left, right = b + c, b - c
            even, odd = left + 2 * a, right - 2 * d
            assert even % 2 == odd % 2 == 0
            peak = max(peak, abs(left), abs(right), abs(even), abs(odd))
            after[prefix + (0,) + suffix] = even // 2
            after[prefix + (1,) + suffix] = odd // 2
        current = after
    assert peak < 2 ** 31
    return current, peak


def digits(row):
    high = [(value + 32) // 64 for value in row]
    low = [value - 64 * upper for value, upper in zip(row, high, strict=True)]
    return low, high, [a + b for a, b in zip(low, high, strict=True)]


def digit_dot(x, w, split_x, split_w):
    issued = []

    def issue(left, right):
        assert len(left) == len(right) <= 256
        bound_x = 128 if split_x else 1024
        bound_w = 128 if split_w else 4096
        assert all(-bound_x <= val < bound_x for val in left)
        assert all(-bound_w <= val < bound_w for val in right)
        result = sum(a * b for a, b in zip(left, right, strict=True))
        issued.append(result)
        return result

    if split_x and split_w:
        a, b, ab = digits(x)
        c, d, cd = digits(w)
        low, high, joint = issue(a, c), issue(b, d), issue(ab, cd)
        result = low + 64 * (joint - low - high) + 4096 * high
    elif split_x:
        a, b, _ = digits(x)
        result = issue(a, w) + 64 * issue(b, w)
    elif split_w:
        c, d, _ = digits(w)
        result = issue(x, c) + 64 * issue(x, d)
    else:
        result = issue(x, w)
    assert result == sum(a * b for a, b in zip(x, w, strict=True))
    assert abs(result) < 2 ** 31
    return result, len(issued), max(map(abs, issued))


def execute(inputs, weights, dims, wide_x, wide_w):
    assert len(inputs) == len(weights) <= (128 if wide_x else 256)
    transformed = [tensor_transform(x, dims, BT) for x in inputs]
    filters = [tensor_transform(w, dims, G) for w in weights]
    results = {}
    count = peak = 0
    for p in grid(4, dims):
        x = [tile[p] for tile in transformed]
        w = [kernel[p] for kernel in filters]
        inner = any(i in (1, 2) for i in p)
        split_w = inner and not wide_w
        assert split_w or all(abs(v) <= (4095 if wide_w else 127) for v in w)
        assert max(map(abs, x)) <= 1016
        results[p], cost, raw = digit_dot(x, w, not wide_x, split_w)
        count += cost
        peak = max(peak, raw)
    values, inverse_peak = inverse(results, dims)
    return values, count, peak, inverse_peak


def direct(inputs, weights, dims):
    return {out: sum(x[tuple(a + b for a, b in zip(out, tap, strict=True))] * w[tap]
                     for x, w in zip(inputs, weights, strict=True)
                     for tap in grid(3, dims))
            for out in grid(2, dims)}
