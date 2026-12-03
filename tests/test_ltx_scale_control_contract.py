"""General source grids cannot silently inherit a POT stochastic bound."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ltx_adaptive_projection import require_scale_mode


@pytest.mark.parametrize("format", ["dyadic3", "linear"])
def test_uniform_rne_explicitly_accepts_general_source_grids(format):
    require_scale_mode(
        SimpleNamespace(case="w8-a8-rne", activation_scale_format=format)
    )


@pytest.mark.parametrize(
    "case", ["w8-adaptive", "w8-a8-sr16", "fp8-a8", "w8-panel-a16"]
)
def test_general_scales_reject_incompatible_execution_contracts(case):
    with pytest.raises(ValueError, match="uniform W8A8 RNE"):
        require_scale_mode(SimpleNamespace(case=case, activation_scale_format="linear"))
