from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refinement_early_join import Configuration, interval_peak, project


def tick_reference(contexts, degrees, cfg):
    arrivals = []
    clock = 0
    for i, c in enumerate(contexts):
        if i:
            clock += cfg.array_period_ticks + (
                cfg.context_gap_ticks if c != contexts[i - 1] else 0
            )
        arrivals.append(clock)
    waiting = []
    jobs = []
    index = retired = now = 0
    last_context = None
    peaks = dict(low=0, high=0, combined=0, packets=0, copy=0, banks=0)
    while True:
        issued = False
        if index < len(degrees) and arrivals[index] == now:
            d = int(degrees[index])
            last_context = int(contexts[index])
            row = dict(low=now + cfg.low_latency_ticks, ready=d == 0, degree=d)
            waiting.append(row)
            if d:
                jobs.append(
                    dict(
                        row=row,
                        context=last_context,
                        left=d * cfg.correction_step_ticks,
                    )
                )
            index += 1
            issued = True
        while waiting and waiting[0]["low"] <= now and waiting[0]["ready"]:
            waiting.pop(0)
            retired += 1
        low = sum(r["low"] <= now for r in waiting)
        high = sum(r["degree"] > 0 and r["ready"] and r["low"] > now for r in waiting)
        peaks["low"] = max(peaks["low"], low)
        peaks["high"] = max(peaks["high"], high)
        peaks["combined"] = max(peaks["combined"], low + high)
        peaks["packets"] = max(peaks["packets"], len(jobs))
        peaks["copy"] = max(peaks["copy"], sum(j["row"]["degree"] * 128 for j in jobs))
        if issued:
            peaks["banks"] = max(
                peaks["banks"], len({j["context"] for j in jobs} | {last_context})
            )
        if retired == len(degrees):
            break
        if jobs:
            jobs[0]["left"] -= 1
            if not jobs[0]["left"]:
                jobs[0]["row"]["ready"] = True
                jobs.pop(0)
        now += 1
    return max(arrivals[-1] + cfg.array_period_ticks, now), peaks


@pytest.mark.parametrize("latency", (0, 3, 12))
@pytest.mark.parametrize("period,step", ((1, 1), (2, 1), (2, 3)))
@pytest.mark.parametrize("gap", (0, 2))
def test_analytic_intervals_match_independent_tick_state(latency, period, step, gap):
    rng = np.random.default_rng(39)
    for _ in range(12):
        context = np.repeat(np.arange(6, dtype=np.int32), 5)
        degree = rng.integers(0, 5, len(context), dtype=np.uint8)
        cfg = Configuration(
            array_period_ticks=period,
            correction_step_ticks=step,
            low_latency_ticks=latency,
            context_gap_ticks=gap,
            degree_limit=4,
        )
        actual = project(context, degree, cfg)
        finish, peaks = tick_reference(context, degree, cfg)
        assert actual["completion_ticks"] == finish
        for field, key in (
            ("peak_waiting_low_vectors", "low"),
            ("peak_ready_high_vectors", "high"),
            ("peak_combined_held_vectors", "combined"),
            ("peak_outstanding_correction_packets", "packets"),
            ("alternative_peak_copied_weight_row_bytes", "copy"),
            ("peak_required_full_weight_banks", "banks"),
        ):
            assert actual[field] == peaks[key]


def test_early_service_trades_low_waiting_for_ready_high_holding():
    context = np.zeros(50, np.int32)
    degree = np.ones(50, np.uint8)
    late = project(
        context,
        degree,
        Configuration(
            array_period_ticks=1,
            correction_step_ticks=1,
            low_latency_ticks=0,
            degree_limit=1,
        ),
    )
    early = project(
        context,
        degree,
        Configuration(
            array_period_ticks=1,
            correction_step_ticks=1,
            low_latency_ticks=8,
            degree_limit=1,
        ),
    )
    assert (
        late["peak_waiting_low_vectors"] == 1 and late["peak_ready_high_vectors"] == 0
    )
    assert (
        early["peak_waiting_low_vectors"] == 0 and early["peak_ready_high_vectors"] == 7
    )
    assert early["conditional_completion_ratio"] == 1


def test_fixed_matrix_latency_does_not_remove_sustained_correction_overload():
    context = np.zeros(500, np.int32)
    degree = np.full(500, 2, np.uint8)
    result = project(
        context,
        degree,
        Configuration(
            array_period_ticks=1,
            correction_step_ticks=1,
            low_latency_ticks=100,
            degree_limit=2,
        ),
    )
    assert result["completion_ticks"] == 1000 and result["ideal_pipeline_ticks"] == 599
    assert result["peak_outstanding_correction_packets"] == 251


def test_copied_rows_are_a_paid_alternative_to_full_bank_pins():
    result = project(
        np.arange(10, dtype=np.int32),
        np.full(10, 8, np.uint8),
        Configuration(array_period_ticks=1, correction_step_ticks=1),
    )
    assert (
        result["alternative_peak_copied_weight_row_bytes"]
        < result["peak_pinned_weight_code_bytes"]
    )
    assert (
        result["alternative_weight_row_copy_write_bytes"]
        == result["alternative_weight_row_copy_read_bytes"]
        == 10240
    )


def test_interval_release_precedes_same_tick_allocation_with_weights():
    starts = np.array([0, 2, 2, 5])
    ends = np.array([2, 4, 5, 5])
    weights = np.array([9, 4, 7, 100])
    assert interval_peak(starts, ends, weights) == 11
    assert interval_peak(starts, ends) == 2


def test_future_layer_work_cannot_hide_unfinished_current_layer():
    from refinement_early_join import project_layers

    context = np.concatenate((np.zeros(20, np.int32), np.full(80, 128, np.int32)))
    degree = np.concatenate((np.full(20, 4, np.uint8), np.zeros(80, np.uint8)))
    cfg = Configuration(array_period_ticks=1, correction_step_ticks=1, degree_limit=4)
    unpartitioned = project(context, degree, cfg)
    causal = project_layers(context, degree, cfg)
    assert unpartitioned["completion_ticks"] == 100
    assert causal["result"]["completion_ticks"] == 160
    assert causal["result"]["ideal_pipeline_ticks"] == 100
    assert [r["layer_index"] for r in causal["layers"]] == [0, 1]
