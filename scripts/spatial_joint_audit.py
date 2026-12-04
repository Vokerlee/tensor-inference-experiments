"""Independent joint-mode optimality brackets, feasibility and work checks.

No allocator, observer or receiver implementation is imported. Saved mode costs
are checked rather than reconstructed from hidden activations. Adjacent optimal
price brackets plus monotonic distortion establish the binary-search threshold;
the discrete heuristic is not asserted to solve the primal knapsack optimally.
"""

import numpy as np


def _best(errors, costs, price, valid):
    best = np.full(errors.shape[:2], np.iinfo(np.uint64).max, np.uint64)
    selected = np.zeros(errors.shape[:2], np.uint8)
    for mode in range(4):
        value = (
            errors[:, :, mode] << np.maximum(price, 0).astype(np.uint64)[:, None]
        ) + (costs[mode] << np.maximum(-price, 0).astype(np.uint64)[:, None])
        use = valid[:, :, mode] & (value <= best)
        best[use], selected[use] = value[use], mode
    spent = np.take_along_axis(errors, selected[..., None], axis=2)[:, :, 0].sum(
        1, dtype=np.uint64
    )
    return selected, spent


def verify(call, arrays, case, size):
    if call.get("source_allocator") != "joint":
        return 0
    assert size == 4 and "energy-t" in case
    protected = not case.startswith("identity")
    assert call["source_joint_protect_first"] == protected
    prefix = call["trace_prefix"]

    def field(name):
        return arrays[prefix + "-joint-" + name]

    errors, costs, valid = field("errors"), field("costs"), field("valid")
    widths = arrays[prefix + "-widths"]
    count = len(widths)
    assert errors.dtype == np.uint64 and errors.shape == (count, 16, 4)
    assert valid.dtype == np.bool_ and valid.shape == errors.shape
    assert np.all(errors < 2**47) and np.all(errors[:, :, :-1] >= errors[:, :, 1:])
    assert (
        not errors[:, :, 3].any()
        and valid[:, :, 3].all()
        and valid[:, int(protected) :, 0].all()
    )
    if protected:
        assert not valid[:, 0, :3].any()
    k = call["shape"][2]
    penalty = call["source_row_penalty_bytes"]
    groups = (k + 255) // 256
    expected = np.array(
        [0, *((k * b + 7) // 8 + 2 * groups + penalty for b in (4, 6, 8))], np.uint64
    )
    assert type(penalty) is int and penalty >= 0 and expected[-1] <= 65535
    np.testing.assert_array_equal(costs, expected)
    lower = arrays[prefix + "-lower_coefficient_norm"]
    assert lower.dtype == np.uint64 and lower.shape == (count,)
    assert np.all(lower <= errors[:, :, 0].sum(1, dtype=np.uint64))
    budget = lower >> int(case.rsplit("t", 1)[1])
    lp, hp = field("low_prices"), field("high_prices")
    assert lp.dtype == hp.dtype == np.int16 and lp.shape == hp.shape == (count,)
    assert np.all((-32 <= lp) & (lp <= hp) & (hp <= 16))
    lm, le = _best(errors, costs, lp, valid)
    hm, he = _best(errors, costs, hp, valid)
    np.testing.assert_array_equal(lm, field("low_modes"))
    np.testing.assert_array_equal(hm, field("high_modes"))
    minimum = lp == hp
    assert np.all(lp[minimum] == -32) and np.all(le[minimum] <= budget[minimum])
    assert np.all(hp[~minimum] - lp[~minimum] == 1)
    assert np.all(le[~minimum] > budget[~minimum]) and np.all(he <= budget)
    # Reconstruct the binary-search path from the independently checked first
    # feasible price. Monotonicity avoids redoing every intermediate key bank.
    lo = np.full(count, -32, np.int16)
    hi = np.where(minimum, -32, 16).astype(np.int16)
    evaluations = np.where(minimum, 1, 2).astype(np.uint8)
    positive = (~minimum).astype(np.uint8)
    while np.any(hi - lo > 1):
        active = np.flatnonzero(hi - lo > 1)
        middle = (lo[active] + hi[active]) // 2
        evaluations[active] += 1
        positive[active] += middle >= 0
        yes = middle >= hp[active]
        hi[active[yes]] = middle[yes]
        lo[active[~yes]] = middle[~yes]
    np.testing.assert_array_equal(lo, lp)
    np.testing.assert_array_equal(hi, hp)
    np.testing.assert_array_equal(evaluations, field("evaluations"))
    np.testing.assert_array_equal(positive, field("positive_evaluations"))
    modes, spent = hm.copy(), he.copy()
    accepted = np.zeros((count, 16), bool)
    rows = np.arange(count)
    priority = sorted(
        range(int(protected), 16),
        key=lambda i: (-max((i // 4).bit_length(), (i % 4).bit_length()), i),
    )
    for i in priority:
        a, b = modes[:, i], lm[:, i]
        ea, eb = errors[rows, i, a], errors[rows, i, b]
        eligible = np.flatnonzero((costs[b] < costs[a]) & (eb >= ea))
        selected = eligible[
            spent[eligible] + eb[eligible] - ea[eligible] <= budget[eligible]
        ]
        spent[selected] += eb[selected] - ea[selected]
        modes[selected, i] = b[selected]
        accepted[selected, i] = True
    np.testing.assert_array_equal(accepted, field("boundary_accepted"))
    np.testing.assert_array_equal(widths, np.array([0, 4, 6, 8], np.uint8)[modes])
    np.testing.assert_array_equal(spent, arrays[prefix + "-upper_coefficient_error"])
    assert np.all(spent <= budget)
    if protected:
        assert np.all(widths[:, 0] == 8)
    total, p = int(evaluations.sum()), int(positive.sum())
    expected_work = dict(
        source_price_evaluations=total,
        source_mode_score_comparisons=48 * total,
        source_mode_score_adds=64 * total,
        source_mode_error_shifts=64 * p,
        source_mode_cost_shifts=4 * (total - p),
        source_budget_reduce_adds=15 * total,
        source_boundary_admissions=(16 - int(protected)) * count,
        source_mode_score_key_bits=64,
    )
    assert all(call[key] == value for key, value in expected_work.items())
    assert call["source_drop_admissions"] == 0 and call["source_order_comparators"] == 0
    return count
