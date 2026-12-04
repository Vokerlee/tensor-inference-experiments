"""Short-vector and fixed-transaction counterexamples for adaptive payloads."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_code_budget_traffic import call_ledger


def test_six_bit_payload_includes_scale_and_observer_alignment():
    call = {"rows": 1, "K": 256, "N": 128, "summary_array_bytes": 6}
    result = call_ledger(
        call, np.ones((1, 1), dtype=bool), 6, 64, padded=False, retain_summaries=True
    )
    assert result["fine8"]["encoded_bytes"] == 260
    assert result["selected"]["encoded_bytes"] == 203
    assert result["fine8"]["group_aligned_bytes"] == 320
    assert result["selected"]["group_aligned_bytes"] == 256
    at256 = call_ledger(
        call, np.ones((1, 1), dtype=bool), 6, 256, padded=False, retain_summaries=True
    )
    assert at256["selected"]["group_aligned_bytes"] == 256


def test_padding_changes_short_vector_code_storage_without_changing_results():
    call = {"rows": 2, "K": 96, "N": 384, "summary_array_bytes": 12}
    mask = np.array([[True], [False]])
    compact = call_ledger(call, mask, 4, 64, padded=False, retain_summaries=False)
    padded = call_ledger(call, mask, 4, 64, padded=True, retain_summaries=False)
    assert compact["fine8"]["encoded_bytes"] == 200
    assert padded["fine8"]["encoded_bytes"] == 520
    assert (
        compact["fp32_final_result_bytes"] == padded["fp32_final_result_bytes"] == 3072
    )
