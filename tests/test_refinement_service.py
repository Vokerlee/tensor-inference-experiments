from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refinement_service import Configuration, simulate


def tick_reference(contexts, degrees, config):
    """Independent cycle stepping; explicit outstanding rows and service work."""
    rows = []
    jobs = []
    now = next_issue = index = 0
    previous = None
    boundary_for = None
    peak_rows = peak_banks = 0
    last_issue = 0
    while index < len(degrees) or rows:
        while rows and rows[0]["ready"]:
            rows.pop(0)
        if index < len(degrees):
            context = int(contexts[index])
            degree = int(degrees[index])
            changed = previous is not None and context != previous
            if changed and boundary_for != index:
                next_issue += config.context_gap_ticks
                boundary_for = index
            can_change = not (changed and config.bank_lifetime == "drain" and rows)
            if now >= next_issue and len(rows) < config.queue_rows and can_change:
                row = dict(ready=degree == 0)
                rows.append(row)
                if degree:
                    jobs.append(
                        dict(
                            context=context,
                            remaining=degree * config.correction_step_ticks,
                            row=row,
                        )
                    )
                while rows and rows[0]["ready"]:
                    rows.pop(0)
                peak_rows = max(peak_rows, len(rows))
                peak_banks = max(
                    peak_banks, len({j["context"] for j in jobs} | {context})
                )
                previous = context
                index += 1
                next_issue = now + config.array_period_ticks
                last_issue = now
        if jobs:
            jobs[0]["remaining"] -= 1
            if jobs[0]["remaining"] == 0:
                jobs[0]["row"]["ready"] = True
                jobs.pop(0)
        now += 1
        while rows and rows[0]["ready"]:
            rows.pop(0)
    return max(now, last_issue + config.array_period_ticks), peak_rows, peak_banks


@pytest.mark.parametrize("lifetime", ("pin", "drain"))
@pytest.mark.parametrize("capacity", (1, 3, 8))
@pytest.mark.parametrize("step,gap", ((1, 0), (2, 0), (4, 7)))
def test_event_model_matches_independent_tick_simulator(lifetime, capacity, step, gap):
    rng = np.random.default_rng(42)
    for _ in range(12):
        context = np.repeat(np.arange(6, dtype=np.int32), 5)
        degree = rng.integers(0, 5, len(context), dtype=np.uint8)
        config = Configuration(
            array_period_ticks=2,
            correction_step_ticks=step,
            queue_rows=capacity,
            degree_limit=4,
            context_gap_ticks=gap,
            bank_lifetime=lifetime,
        )
        actual = simulate(context, degree, config)
        finish, rows, banks = tick_reference(context, degree, config)
        assert actual["completion_ticks"] == finish
        assert actual["peak_pending_rows"] == rows
        assert actual["peak_required_weight_banks"] == banks


def test_zero_correction_rows_still_need_ordered_result_holding():
    context = np.zeros(8, np.int32)
    degree = np.array([8, 0, 0, 0, 0, 0, 0, 0], np.uint8)
    small = simulate(context, degree, Configuration(array_period_ticks=1, queue_rows=2))
    large = simulate(
        context, degree, Configuration(array_period_ticks=1, queue_rows=16)
    )
    assert small["queue_stall_ticks"] > 0 and small["peak_pending_rows"] == 2
    assert large["queue_stall_ticks"] == 0 and large["peak_pending_rows"] == 8


def test_boundary_drain_releases_old_weights_at_a_service_cost():
    contexts = np.array([0, 1, 2, 3], np.int32)
    degrees = np.full(4, 8, np.uint8)
    pin = simulate(contexts, degrees, Configuration(array_period_ticks=1))
    drain = simulate(
        contexts, degrees, Configuration(array_period_ticks=1, bank_lifetime="drain")
    )
    assert pin["peak_required_weight_banks"] == 4
    assert (
        drain["peak_required_weight_banks"] == 1 and drain["boundary_drain_ticks"] > 0
    )


def test_no_corrections_has_no_extra_completion_or_pending_result_state():
    result = simulate(
        np.arange(10, dtype=np.int32),
        np.zeros(10, np.uint8),
        Configuration(context_gap_ticks=7),
    )
    assert result["completion_ticks"] == result["ideal_arrival_ticks"]
    assert (
        result["peak_pending_rows"] == 0 and result["peak_required_weight_banks"] == 1
    )


def test_event_stream_preserves_bank_loop_order_and_skips_zero_rows():
    from refinement_service import events

    selected = np.zeros((16, 12), np.uint8)
    selected[4] = 2
    live = np.ones_like(selected)
    live[0, 0] = 0
    arrays = {"d0": selected, "d1": selected, "l0": live, "l1": live}
    groups = [
        dict(
            arrays=dict(
                selected_degree=dict(key="d" + str(i)), live=dict(key="l" + str(i))
            )
        )
        for i in range(2)
    ]
    count = 4 * sum(int(arrays["l" + str(i)].sum()) for i in range(2))
    steps = 4 * sum(int(arrays["d" + str(i)].sum()) for i in range(2))
    case = dict(
        issued_vectors=count,
        layers=[dict(work=dict(padded_vector_correction_steps=steps))],
        row_trace=dict(
            layers=[dict(batches=[dict(windows=4), dict(windows=8)], groups=groups)]
        ),
    )
    context, degree = events(case, arrays)
    assert len(context) == count and int(degree.sum()) == steps
    np.testing.assert_array_equal(
        context[:7], np.array([0, 0, 0, 4, 4, 4, 4], np.int32)
    )
    assert np.all(degree[3:7] == 2)
    # The second source batch reuses the same physical weight identities.
    assert context[4 * 2 * (16 * 4 - 1)] == 0
