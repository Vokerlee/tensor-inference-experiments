from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_packet_batch_dominance import footprint


def test_full_sana_partials_fit_but_large_m_breaks_the_argument():
    assert footprint(1024) == dict(
        argument_bytes=99584, result_bytes=655360, side_bytes=2056
    )
    assert footprint(16384)["result_bytes"] > 4 << 20
