"""Paired classifier transitions and repeated-input alignment/corruption guards."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_grn_precision_vision import quality, subset


def test_changes_distinguish_gained_lost_and_changed_both_wrong():
    labels = np.zeros(4, np.int64)
    before = np.eye(3, dtype=np.float32)[[0, 1, 1, 0]]
    after = np.eye(3, dtype=np.float32)[[1, 0, 2, 0]]
    result = quality(after, labels, before)
    assert result["correct"] == 2 and result["agreement"] == 1
    assert result["gained"] == result["lost"] == result["changed_both_wrong"] == 1


def bundle(order):
    rows = {name: np.array([int(name), -int(name)], np.float32) for name in order}
    report = dict(
        dataset=dict(
            manifest=[
                dict(sha256=name, processed_identity=dict(sha256="p" + name))
                for name in order
            ]
        ),
        cases=[
            dict(
                case="x",
                calls=[
                    dict(
                        input_index=i,
                        trace_prefix="call" + str(i),
                        layer="m",
                        source_identity=name,
                    )
                    for i, name in enumerate(order)
                ],
            )
        ],
    )
    return (
        report,
        dict(x=np.stack([rows[name] for name in order])),
        np.array([int(name) for name in order]),
    )


def test_repeat_alignment_uses_identity_and_all_receiving_records():
    smaller, larger = bundle(["3", "1"]), bundle(["1", "2", "3"])
    result = subset(smaller, larger)
    assert result["matched_larger_indices"] == [2, 0]
    assert result["matching_receiving_call_records"] == 2
    assert not result["independent_holdout"]


def test_repeat_alignment_rejects_changed_logits_or_changed_source():
    smaller, larger = bundle(["3", "1"]), bundle(["1", "2", "3"])
    larger[1]["x"][2, 0] = np.nextafter(larger[1]["x"][2, 0], np.float32(np.inf))
    with pytest.raises(AssertionError):
        subset(smaller, larger)
    larger = bundle(["1", "2", "3"])
    larger[0]["cases"][0]["calls"][2]["source_identity"] = "different"
    with pytest.raises(AssertionError):
        subset(smaller, larger)
