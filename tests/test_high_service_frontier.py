from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_high_service_frontier import frontier


def test_fixed_control_gain_is_not_mistaken_for_a_gain_over_context_oracle():
    result = frontier([
        dict(direct={"0": 10, "4": 20}, live={"candidate": 12}),
        dict(direct={"0": 20, "4": 10}, live={"candidate": 12}),
    ])
    assert result["best_fixed_direct_ticks"] == 30
    assert result["direct_context_oracle_ticks"] == 20
    assert result["candidates"][0]["reduction_vs_best_fixed_direct"] > 0
    assert result["candidates"][0]["reduction_vs_direct_context_oracle"] < 0
    assert result["combined_oracle_headroom"] == 0
