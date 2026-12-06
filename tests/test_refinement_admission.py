"""Compare work admission with an independent explicit serial FIFO server."""

from collections import deque

import numpy as np
import pytest

from refinement_admission import Configuration, admit


def tick_oracle(degrees, live, config):
    queue = deque()
    choices, debt = [], []
    seen = False
    for raw, active in zip(degrees, live, strict=True):
        if not active:
            choices.append(False)
            debt.append(sum(queue))
            continue
        if seen:
            for _ in range(config.array_period_ticks):
                if queue:
                    queue[0] -= 1
                    if queue[0] == 0:
                        queue.popleft()
        seen = True
        degree = int(raw)
        keep = (
            0 < degree <= config.degree_limit
            and sum(queue) + degree * config.correction_step_ticks
            <= config.capacity_steps * config.correction_step_ticks
        )
        if keep:
            queue.extend([config.correction_step_ticks] * degree)
        choices.append(keep)
        debt.append(sum(queue))
    return np.array(choices), np.array(debt)


@pytest.mark.parametrize("seed", range(12))
def test_independent_serial_work_oracle(seed):
    rng = np.random.default_rng(seed)
    d = rng.integers(0, 257, 150, dtype=np.uint16)
    d[::3] %= 9
    live = rng.random(150) > 0.1
    d[~live] = 0
    config = Configuration(
        int(rng.integers(1, 17)), int(rng.integers(1, 33)), int(rng.integers(1, 8))
    )
    chosen, debt, stats = admit(d, live, config)
    expected, expected_debt = tick_oracle(d, live, config)
    np.testing.assert_array_equal(chosen, expected)
    np.testing.assert_array_equal(debt, expected_debt)
    assert debt.max() <= stats["capacity_work_ticks"]


def test_future_degrees_do_not_change_past_decisions():
    d = np.array([4, 8, 1, 2, 0, 7, 8], np.uint16)
    live = np.ones(7, bool)
    config = Configuration(8, 8)
    prefix = admit(d[:4], live[:4], config)
    complete = admit(d, live, config)
    np.testing.assert_array_equal(prefix[0], complete[0][:4])
    np.testing.assert_array_equal(prefix[1], complete[1][:4])


def test_inactive_source_rows_do_not_supply_free_matrix_time():
    d = np.array([8, 0, 0, 0, 1], np.uint16)
    live = np.array([1, 0, 0, 0, 1], bool)
    chosen, debt, _ = admit(d, live, Configuration(8, 8))
    assert chosen.tolist() == [True, False, False, False, False]
    assert debt.tolist() == [64, 64, 64, 64, 60]


def test_accepting_first_row_means_paid_queued_work_not_free_service():
    chosen, debt, stats = admit(
        np.array([8], np.uint16), np.array([True]), Configuration(8, 8)
    )
    assert chosen[0] and debt[0] == 64
    assert stats["observation_finish_ticks"] == 0
    assert stats["final_outstanding_work_ticks"] == 64
