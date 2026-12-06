from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_representation_costs import GM_ACTIONS, sensitivity


def test_exact_byte_sensitivity_keeps_other_costs_out_of_its_claim():
    raw = {key: 0 for key in GM_ACTIONS}
    raw.update(
        gm_raw_read_bytes=100,
        array_lhs_payload_bytes=256,
        array_result_payload_bytes=512,
        array_program_code_bytes=1000,
    )
    first = dict(raw, gm_raw_read_bytes=40, array_program_code_bytes=500)
    second = dict(first, array_lhs_payload_bytes=512, array_result_payload_bytes=1024)
    result = sensitivity(
        dict(actions=raw), dict(actions=first, two_part_actions=second)
    )
    assert result["raw_minus_producer_general_bytes"] == 60
    assert result["raw_minus_producer_program_bytes"] == 500
    assert result["two_edge_gm_to_port_ratio_at_two_parts"] == dict(
        numerator=64, denominator=5, decimal=12.8
    )
    first["gm_raw_read_bytes"] = 101
    assert (
        sensitivity(dict(actions=raw), dict(actions=first, two_part_actions=second))[
            "two_edge_gm_to_port_ratio_at_two_parts"
        ]
        is None
    )
