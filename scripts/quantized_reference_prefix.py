"""Finite-sign residual checks with predetermined quantizer-margin prefixes.

Research prototype: declared sequential FP32 reference, exact bounded INT64
projection arithmetic on dyadic inputs. This is a simulator-side verifier,
not an extra hardware controller GEMM or a target-device performance model.
"""

import math
from time import perf_counter

import numpy as np

def reference(a, b, rows=None, columns=None):
    if rows is None:
        value = np.zeros((a.shape[0], b.shape[1]), dtype=np.float32)
        for k in range(a.shape[1]):
            value = np.float32(value + np.float32(a[:, k:k + 1] * b[k:k + 1]))
    else:
        value = np.zeros(len(rows), dtype=np.float32)
        for k in range(a.shape[1]):
            value = np.float32(value + np.float32(a[rows, k] * b[k, columns]))
    return value


def quantize(value, bits):
    bound = 2 ** (bits - 1) - 1
    maximum = np.max(np.abs(value.astype(np.float64)), axis=1)
    powers = np.frexp(maximum)[1]
    base = powers - (bits - 1)
    exponent = np.where(maximum == 0, 0, base + (maximum > np.ldexp(float(bound), base))).astype(np.int32)
    step = np.exp2(exponent)
    codes = np.clip(np.rint(value / step[:, None]), -bound, bound).astype(np.int16)
    return codes, exponent


def grid_codes(value, fractional_bits):
    scaled = np.ldexp(value.astype(np.float64), fractional_bits)
    if not np.isfinite(scaled).all() or np.max(np.abs(scaled)) >= 2**52:
        raise ValueError("bounded finite dyadic grid required")
    integer = scaled.astype(np.int64)
    if not np.array_equal(integer.astype(np.float64), scaled):
        raise ValueError("value does not belong to the declared grid")
    return integer


def reference_error_bound(a, b):
    """Standard gamma_(2K) bound under verify()'s normal dyadic contract."""
    k = a.shape[1]
    gamma = np.nextafter((2 * k * 2.0**-24) / (1 - 2 * k * 2.0**-24), np.inf)
    # Inputs in this experiment have squares and squared sums exactly
    # representable in FP64. Outward square roots/products avoid underbounds.
    lhs = np.nextafter(np.sqrt(np.sum(a.astype(np.float64)**2, axis=1)), np.inf)
    rhs = np.nextafter(np.sqrt(np.sum(b.astype(np.float64)**2, axis=0)), np.inf)
    return np.nextafter(np.nextafter(lhs[:, None] * rhs[None], np.inf) * gamma, np.inf)


def verify(a, b, candidate, bits, *, method, seed, delta=1e-6, batch=4,
           a_fractional=4, b_fractional=4):
    """Return codes/scales with a conditional probabilistic certificate.

    The source-bound comparator additionally assumes |AB-candidate|<=beta;
    it is not a verifier of an arbitrary candidate. The sketch path does not
    need that assumption. Inputs/candidate and the whole prefix family must
    precede fresh independent uniform signs. Norms, projection updates and
    reference multiplication follow the checked bounded dyadic contract.
    """
    start = perf_counter()
    if (method not in ("source-bound", "sketch") or bits not in (4, 8)
            or not 0 < delta < 1 or batch < 1
            or not 0 <= a_fractional <= 30 or not 0 <= b_fractional <= 30
            or a.dtype != np.float32 or b.dtype != np.float32 or candidate.dtype != np.float32
            or a.ndim != 2 or b.ndim != 2 or candidate.shape != (a.shape[0], b.shape[1])
            or a.shape[1] != b.shape[0] or not 1 <= a.shape[1] <= 512
            or not 1 <= b.shape[1] <= 512 or a.shape[0] < 1):
        raise ValueError("declared finite FP32/grid/shape/method contract required")
    m, k = a.shape
    n = b.shape[1]
    ai, bi = grid_codes(a, a_fractional), grid_codes(b, b_fractional)
    fractional = a_fractional + b_fractional
    ci = grid_codes(candidate, fractional)
    # Every signed projection prefix and correction update fits INT64. The
    # bounds are Python integers, so validation cannot overflow silently.
    if int(np.abs(ai).max()) > 2**20 or int(np.abs(bi).max()) > 2**20:
        raise ValueError("scaled operands exceed the exact norm-sum contract")
    prefix_bound = 2 * k * n * int(np.abs(ai).max()) * int(np.abs(bi).max())
    prefix_bound += 2 * n * int(np.abs(ci).max())
    if fractional > 60 or prefix_bound >= 2**61:
        raise ValueError("projection/reference grid outside the bounded contract")
    q, exponent = quantize(candidate, bits)
    bound = 2 ** (bits - 1) - 1
    step = np.exp2(exponent)
    lower = (q.astype(np.float64) - 0.5) * step[:, None]
    upper = (q.astype(np.float64) + 0.5) * step[:, None]
    lower[q == -bound], upper[q == bound] = -np.inf, np.inf
    margin = np.minimum(candidate - lower, upper - candidate)
    beta = reference_error_bound(a, b)
    effective = np.nextafter(margin - beta, -np.inf)
    # Candidate maximum first, then a fixed margin ordering. This order and
    # every possible exact-reference prefix are independent of fresh signs.
    order = np.argsort(effective, axis=1, kind="stable")
    maximum_index = np.argmax(np.abs(candidate), axis=1)
    for row in range(m):
        order[row] = np.concatenate(([maximum_index[row]], order[row][order[row] != maximum_index[row]]))
    probes = math.ceil(math.log2(m * (n + 1) / delta)) if method == "sketch" else 0
    signs = np.random.default_rng(seed).integers(0, 2, (n, probes), dtype=np.int64) * 2 - 1
    projection_start = perf_counter()
    z = ai @ (bi @ signs) - ci @ signs if probes else None
    projection_seconds = perf_counter() - projection_start
    selected = np.zeros((m, n), dtype=bool)
    known = np.zeros((m, n), dtype=np.float32)
    prefixes = np.zeros(m, dtype=np.int32)
    done = np.zeros(m, dtype=bool)
    fallback = np.zeros(m, dtype=bool)
    accepted_u = np.zeros(m, dtype=np.float64)
    queried, rounds, query_seconds = 0, 0, 0.0
    while not done.all():
        rows_to_query, columns_to_query = [], []
        for row in np.flatnonzero(~done):
            count = int(prefixes[row])
            if count == n:
                codes, actual_exponent = quantize(known[row:row + 1], bits)
                q[row], exponent[row] = codes[0], actual_exponent[0]
                fallback[row] = True
                done[row] = True
                continue
            tail = order[row, count:]
            if probes:
                # Integer projection converted outward to a physical bound.
                u = np.nextafter(math.ldexp(float(np.abs(z[row]).max()), -fractional), np.inf)
                errors = np.nextafter(u + beta[row, tail], np.inf)
            else:
                u = 0.0
                errors = np.nextafter(2 * beta[row, tail], np.inf)
            exact_max = float(np.abs(known[row, selected[row]]).max()) if count else 0.0
            low = max(exact_max, float(np.maximum(np.nextafter(np.abs(candidate[row, tail]) - errors, -np.inf), 0).max()))
            high = max(exact_max, float(np.nextafter(np.abs(candidate[row, tail]) + errors, np.inf).max()))
            scale_stable = low > bound * step[row] / 2 and high <= bound * step[row]
            if count and scale_stable and np.all(errors < margin[row, tail]):
                q[row, selected[row]] = np.clip(np.rint(known[row, selected[row]] / step[row]), -bound, bound).astype(np.int16)
                accepted_u[row] = u
                done[row] = True
                continue
            amount = min(n - count, batch)
            columns = order[row, count:count + amount]
            rows_to_query.extend([int(row)] * amount)
            columns_to_query.extend(map(int, columns))
            prefixes[row] += amount
        if not rows_to_query:
            continue
        rr, cc = np.asarray(rows_to_query), np.asarray(columns_to_query)
        query_start = perf_counter()
        values = reference(a, b, rr, cc)
        query_seconds += perf_counter() - query_start
        selected[rr, cc], known[rr, cc] = True, values
        if probes:
            residual = grid_codes(values, fractional) - ci[rr, cc]
            # Repeated row indices require accumulation, not fancy-index -=.
            np.add.at(z, rr, -residual[:, None] * signs[cc])
        queried += len(rr)
        rounds += 1
    elapsed = perf_counter() - start
    arrays = dict(codes=q, exponents=exponent, prefixes=prefixes, fallback=fallback,
                  selected=selected, reference_values=known, accepted_u=accepted_u,
                  signs=signs.astype(np.int8), order=order.astype(np.int16))
    statistics = dict(method=method, bits=bits, shape=[m, k, n], delta=delta, probes=probes,
                      reference_entries=queried, total_entries=m * n, fallback_rows=int(fallback.sum()),
                      rounds=rounds, seconds=elapsed, projection_seconds=projection_seconds,
                      reference_query_seconds=query_seconds,
                      projection_integer_macs=probes * (k * n + m * k + m * n),
                      reference_scalar_macs=queried * k)
    return arrays, statistics

