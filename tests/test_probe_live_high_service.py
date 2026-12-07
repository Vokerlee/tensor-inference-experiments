from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_live_high_service import capacity, scenarios


def test_sweep_has_unique_declared_scenarios():
    rows = scenarios()
    assert len(rows) == len(set(rows)) == 20
    assert {source for _, source in rows} == {1, 4}


def test_separate_fifo_does_not_fit_full_m128_n4096_result_arena():
    row = capacity(128, 4096, 512, live=True)
    assert row["output_partial_bytes"] == 2 * 1024**2
    assert not row["result_2mib_fit"]
    assert row["proposed_arg_fifo_2mib_fit"]
    assert row["arg_fifo_requires_separate_proposed_write_and_read_path"]
    assert capacity(64, 4096, 64 * 1024, live=True)["result_2mib_fit"]
