from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sana_frozen_decoder_scope import derive


@pytest.mark.parametrize("corruption", [None, "missing", "duplicate", "capture"])
def test_scope_uses_native_order_without_metrics_and_rejects_bad_coverage(corruption):
    reference = dict(
        status="complete",
        repeats=[
            dict(
                convolutions=[
                    dict(layer="a", dense_macs=2),
                    dict(layer="b", dense_macs=3),
                    dict(layer="c", dense_macs=5),
                ]
            )
        ],
    )
    frozen = dict(
        status="complete",
        operators=[dict(capture=c, layer=name) for c in (0, 1) for name in ("b", "a")],
    )
    damaged = deepcopy(frozen)
    if corruption == "missing":
        reference["repeats"][0]["convolutions"] = reference["repeats"][0][
            "convolutions"
        ][1:]
    elif corruption == "duplicate":
        damaged["operators"].append(damaged["operators"][0])
    elif corruption == "capture":
        damaged["operators"].pop()
    if corruption:
        with pytest.raises(ValueError):
            derive(reference, damaged)
    else:
        result = derive(reference, frozen)
        assert result["selected_layers"] == ["a", "b"] and result["fraction"] == 0.5
