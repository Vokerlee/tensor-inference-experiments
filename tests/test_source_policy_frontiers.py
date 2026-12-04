"""Paired errors distinguish corrected answers from changed wrong answers."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_source_policy_frontiers import outcomes


def test_paired_transition_inventory():
    teacher = np.eye(3)[[0, 0, 1, 0]]
    changed = np.eye(3)[[0, 1, 0, 2]]
    target = np.array([0, 0, 0, 1])
    result = outcomes(changed, teacher, target)
    assert result["prediction_changes"] == 3
    assert result["became_correct"] == result["became_wrong"] == 1
    assert result["changed_but_both_wrong"] == 1
    assert result["changed_indices"] == [1, 2, 3]
