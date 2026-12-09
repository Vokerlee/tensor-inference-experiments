"""Exact conditional moments, full path guarantees and causality failures."""

from fractions import Fraction as F
from itertools import product

from recurrent_state_budget import Step, backward_ceilings, diagonal_envelopes, enumerate_policy, quantizer, rounding_outcomes


def trace(forgetting=False):
    steps = []
    for t, value in enumerate((F(5, 16), F(-3, 8), F(7, 16), F(1, 8))):
        alpha = F(1, 2) if forgetting and t else F(1)
        diagonal = (alpha / 2, alpha) if t == 0 else (alpha, alpha / 2)
        update = (value / 2, F(0)) if t == 0 else (F(0), value / 2)
        query = (F(16), F(0)) if t == 3 else (F(0), F(1))
        steps.append(Step(diagonal, update, query, alpha))
    return (F(23, 32), F(-17, 64)), tuple(steps), (F(1, 64),) * 4


def test_conditional_rounding_moments_and_containing_codes():
    for bits, numerator in product((4, 8), range(-127, 128)):
        state = (F(numerator, 128), F(17, 64))
        spacing, variance = quantizer(state, bits)
        outcomes = rounding_outcomes(state, spacing)
        assert sum(p for _, p in outcomes) == 1
        for coordinate in range(2):
            assert sum(p * (s[coordinate] - state[coordinate]) for s, p in outcomes) == 0
            assert sum(p * (s[coordinate] - state[coordinate])**2 for s, p in outcomes) == variance[coordinate]
        assert sum(p * (s[0] - state[0]) * (s[1] - state[1]) for s, p in outcomes) == 0
        assert max(variance) <= spacing**2 / 4
        assert all(abs(v / spacing) <= 2 ** (bits - 1) - 1 for s, _ in outcomes for v in s)


def test_backward_envelope_protects_every_branch_and_both_read_timings():
    for forgetting in (False, True):
        initial, steps, tolerance = trace(forgetting)
        layers = enumerate_policy(initial, steps, tolerance, "lookahead")
        for layer in layers:
            assert all(d["feasible"] for d in layer["decisions"])
            assert layer["pre_write_mse"] <= layer["tolerance"]
            assert layer["post_write_mse"] <= layer["tolerance"]


def test_high_precision_fallback_does_not_restore_lost_history():
    initial, steps, tolerance = trace()
    current = enumerate_policy(initial, steps, tolerance, "current")
    assert current[-1]["pre_write_mse"] > tolerance[-1]
    assert all(not d["feasible"] and d["bits"] is None for d in current[-1]["decisions"])
    assert current[-1]["pre_write_mse"] == current[-1]["post_write_mse"]


def test_zero_query_and_reset_do_not_constrain_unused_history():
    steps = (Step((F(1),), (F(0),), (F(0),), F(1)),
             Step((F(0),), (F(1),), (F(1),), F(0)))
    assert backward_ceilings(steps, (F(0), F(1, 64))) == (None, F(1, 64))


def test_future_query_selected_from_noise_invalidates_fixed_query_bound():
    # Independent +/-1 noise has covariance I. A subsequent query aligned with
    # that error has squared read error 4 and squared query norm 2: 4 > 2*1.
    errors = tuple(product((F(-1), F(1)), repeat=2))
    mse = sum(sum(x * x for x in error)**2 for error in errors) / 4
    query_norm_squared = F(2)
    assert mse == 4 and mse > query_norm_squared


def test_scalar_envelope_has_no_payload_advantage_at_matched_quality():
    initial, steps, tolerance = trace(True)
    tolerance = tolerance[:3] + (F(1, 256),)
    fixed4 = enumerate_policy(initial, steps, tolerance, "fixed4")
    adaptive = enumerate_policy(initial, steps, tolerance, "lookahead")
    assert fixed4[-1]["pre_write_mse"] > tolerance[-1]
    assert all(layer["post_write_mse"] <= layer["tolerance"] for layer in adaptive)
    expected_total_bits = sum(sum(d["probability"] * (32 if d["bits"] is None else d["bits"])
                                  for d in layer["decisions"]) for layer in adaptive)
    assert expected_total_bits == 4 * 8


def test_diagonal_ledger_is_valid_but_does_not_remove_shared_grid_cost():
    for forgetting, tight in product((False, True), repeat=2):
        initial, steps, tolerance = trace(forgetting)
        if tight:
            tolerance = tolerance[:3] + (F(1, 256),)
        adaptive = enumerate_policy(initial, steps, tolerance, "diagonal")
        for layer in adaptive:
            assert all(d["feasible"] for d in layer["decisions"])
            assert layer["post_write_mse"] <= layer["tolerance"]
            assert layer["pre_write_mse"] <= layer["tolerance"]
        weights = diagonal_envelopes(steps, tolerance)
        for t in range(len(steps) - 1):
            assert all(a * a * h <= old for a, h, old in zip(steps[t + 1].diagonal, weights[t + 1], weights[t], strict=True))
        if tight:
            expected_bits = sum(sum(d["probability"] * (32 if d["bits"] is None else d["bits"])
                                    for d in layer["decisions"]) for layer in adaptive)
            assert expected_bits == 32
