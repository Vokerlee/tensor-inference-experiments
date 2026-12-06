from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lattice_format_selection import CERTIFIED, PROXY, decision, encode
from lowbit_extension import encode as ordinary_encode
from integer_microscale_source import encode as family_encode


@pytest.mark.parametrize(
    "policy", ["uniform5", "linear5", "integer-fp4-m10", "integer-fp4-m10-ceil"]
)
def test_family_adapter_preserves_strong_and_integer_microfactor_controls(policy):
    x = np.arange(390, dtype=np.float32)[None, :] / 13
    result = encode(x, outputs=128, policy=policy)
    expected = family_encode(x, outputs=128, policy=policy)
    np.testing.assert_array_equal(result.codes, expected.codes)
    np.testing.assert_array_equal(result.exponents, expected.exponents)
    assert result.counts == expected.counts


def test_certificate_handles_a_proxy_that_selects_the_wrong_source_candidate():
    # This two-component source actually reverses the integer proxy's ranking.
    u = np.array([[0.49, -0.49]])
    a, b = np.array([[0, 2]]), np.array([[2, 1]])
    first, delta, margin = decision(np.rint(u), a, b, certified=False)
    second, _, _ = decision(np.rint(u), a, b, certified=True)
    assert (
        first.item() and not second.item() and delta.item() == -1 and margin.item() == 3
    )
    assert np.square(u - a).sum() > np.square(u - b).sum()
    # Independently check the analytic bound on quarter steps and integer codes.
    for u in np.arange(-8, 8.25, 0.25):
        for a in range(-8, 9):
            for b in range(-8, 9):
                r = np.rint(u)
                d0 = (r - a) ** 2 - (r - b) ** 2
                true = (u - a) ** 2 - (u - b) ** 2
                assert abs(true - d0) <= abs(a - b)


@pytest.mark.parametrize("width", [37, 256, 390])
def test_selected_certificate_never_increases_ideal_source_sse_with_valid_tails(width):
    rng = np.random.default_rng(width)
    x = rng.normal(size=(80, width)).astype(np.float32)
    x[0] = 0
    x[1, :32] = 2
    x[1, -1] = 120
    result = encode(x, outputs=128, policy=CERTIFIED)
    old = ordinary_encode(x, outputs=128, policy="uniform5")
    cells = np.pad(x, ((0, 0), (0, (-width) % 256))).reshape(80, -1, 256)
    actual = np.ldexp(result.codes.astype(np.float64), result.exponents[..., None])
    baseline = np.ldexp(old.codes.astype(np.float64), old.exponents[..., None])
    assert np.all(
        np.square(actual - cells).sum(-1) <= np.square(baseline - cells).sum(-1)
    )
    assert result.fine.any() and not result.fine[0].any()
    assert not result.codes.reshape(80, -1)[:, width:].any()
    assert result.counts["total_encoder_values"] == 3 * x.size
    assert result.counts["source_mode_bytes"] == 80 * ((width + 255) // 256)


def test_direct_original_source_rounding_matches_baseline_on_rejected_groups():
    # RNE(4.5)=4 then RNE(4/8)=0 would differ from direct RNE(4.5/8)=1.
    x = np.full((1, 256), 120, np.float32)
    x[0, 0] = 4.5
    for policy in (CERTIFIED, PROXY):
        result = encode(x, outputs=128, policy=policy)
        old = ordinary_encode(x, outputs=128, policy="uniform5")
        assert not result.fine.item()
        np.testing.assert_array_equal(result.codes, old.codes)
        assert result.codes[0, 0, 0] == 1
