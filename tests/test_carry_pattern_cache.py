from pathlib import Path
from itertools import product
import random
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from carry_pattern_cache import row_order, simulate
from audit_carry_pattern_cache import replay


def run(patterns, *, lines=1, cohort=64, replacement="lru", kind="result"):
    return simulate(
        patterns, lines=lines, cohort=cohort, replacement=replacement, kind=kind
    )


def test_result_hit_is_signed_and_charges_fill_and_read():
    p = ((3, 1), (255, -1))
    opposite = ((3, -1), (255, 1))
    r = run([p, p, opposite])
    assert (r["hits"], r["misses"], r["evictions"]) == (1, 2, 1)
    assert r["saved_vector_steps"] == 2 and r["rhs_read_bytes"] == 512
    assert r["local_value_read_bytes"] == 512
    assert r["local_value_write_bytes"] == 1024 and r["state_bytes"] == 528


def test_rejected_rows_still_advance_cold_cohort_boundary():
    p = ((0, 1),)
    r = run([p, None, p, p], cohort=2)
    assert (r["hits"], r["misses"]) == (1, 2)
    assert run([p, p], cohort=1)["hits"] == 0


def test_fifo_and_lru_have_different_actual_evictions():
    a, b, c = (((k, 1),) for k in range(3))
    assert run([a, b, a, c, a], lines=2)["hits"] == 2
    assert run([a, b, a, c, a], lines=2, replacement="fifo")["hits"] == 1


def test_weight_row_control_reuses_weights_without_removing_vector_work():
    r = run([((1, 1), (2, -1)), ((1, -1), (2, 1))], lines=2, kind="weight-row")
    assert r["hits"] == 2 and r["rhs_read_bytes"] == 256
    assert r["saved_vector_steps"] == 0 and r["remaining_vector_steps"] == 4
    assert r["local_value_read_bytes"] == r["local_value_write_bytes"] == 256


def test_bypass_and_two_legal_sample_orders():
    p = ((1, 1),)
    r = run([p, p], lines=0)
    assert r["remaining_vector_steps"] == 2 and r["rhs_read_bytes"] == 256
    assert r["lookups"] == r["state_bytes"] == r["local_value_write_bytes"] == 0
    assert row_order(8, "window-major") == (0, 2, 4, 6, 1, 3, 5, 7)
    assert row_order(8, "subtile-major") == tuple(range(8))


@pytest.mark.parametrize("pattern", [(), ((256, 1),), ((1, 2),), ((1, 1), (1, -1))])
def test_rejects_illegal_pattern(pattern):
    with pytest.raises(ValueError):
        run([pattern])


def test_randomized_independent_timestamp_replay():
    generator = random.Random(137)
    comparisons = 0
    for _ in range(100):
        stream = [
            generator.choice((None, ((0, 1),), ((0, -1),), ((1, 1), (255, -1))))
            for _ in range(67)
        ]
        for lines, cohort, replacement, kind in product(
            (0, 1, 4), (1, 16, 64), ("fifo", "lru"), ("result", "weight-row")
        ):
            settings = dict(
                lines=lines, cohort=cohort, replacement=replacement, kind=kind
            )
            assert simulate(stream, **settings) == replay(
                stream, dict(threshold=8, **settings)
            )
            comparisons += 1
    assert comparisons == 3600
