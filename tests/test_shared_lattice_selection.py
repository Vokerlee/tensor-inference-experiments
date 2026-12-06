from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lattice_format_selection as direct
from shared_lattice_selection import encode


@pytest.mark.parametrize("width", [1, 37, 256, 390])
@pytest.mark.parametrize("policy", [direct.PROXY, direct.CERTIFIED])
def test_complete_shared_frontend_matches_direct_codes_modes_metadata_and_costs(
    width, policy
):
    rng = np.random.default_rng(width)
    x = rng.normal(size=(11, width)).astype(np.float32)
    x[0] = 0
    x[1] *= 2.0**-120
    x[2] *= 2.0**110
    x[1, -1] = 120 * 2.0**-125
    x[2, -1] = 120 * 2.0**120
    old = direct.encode(x, outputs=384, policy=policy)
    new = encode(x, outputs=384, policy=policy)
    np.testing.assert_array_equal(new.codes, old.codes)
    np.testing.assert_array_equal(new.exponents, old.exponents)
    np.testing.assert_array_equal(new.fine, old.fine)
    assert {key: new.counts[key] for key in old.counts} == old.counts
    assert new.counts["shared_source_bit_decodes"] == x.size
    assert new.counts["shared_integer_candidate_values"] == 2 * x.size
    groups = (width + 255) // 256
    assert (
        new.counts["reference_padded_shared_source_bit_decodes"]
        == len(x) * groups * 256
    )
    assert new.counts["reference_carrier_container_bytes"] == len(x) * groups * 512
    assert new.counts["logical_shared_carrier_payload_bytes"] == sum(
        len(x) * ((10 * min(256, width - 256 * g) + 7) // 8) for g in range(groups)
    )


def test_lattice_modes_do_not_call_the_direct_source_encoder(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the shared path must not execute a hidden direct encoder")

    monkeypatch.setattr(direct, "fp4_encode", forbidden)
    x = np.arange(390, dtype=np.float32)[None, :] / 13
    for policy in [direct.PROXY, direct.CERTIFIED]:
        result = encode(x, outputs=128, policy=policy)
        assert result.codes.shape == (1, 2, 256)
        assert result.counts["shared_source_bit_decodes"] == x.size


@pytest.mark.parametrize("policy", ["uniform5", "linear5", "integer-fp4-m10"])
def test_controls_keep_their_original_family_route(policy):
    x = np.ones((2, 390), np.float32)
    old, new = direct.encode(x, outputs=128, policy=policy), encode(
        x, outputs=128, policy=policy
    )
    np.testing.assert_array_equal(old.codes, new.codes)
    assert old.counts == new.counts
