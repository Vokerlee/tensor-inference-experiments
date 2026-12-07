from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quarter_lattice_source import encode, round_shift


@pytest.mark.parametrize("exponent", [-125, -10, 0, 120])
def test_extended_carrier_preserves_every_fine_and_coarse_tie(exponent):
    cuts = np.arange(-253.5, 254, 0.5, dtype=np.float32)
    values = np.ldexp(cuts, exponent)
    source = np.stack(
        (
            np.nextafter(values, np.float32(-np.inf)),
            values,
            np.nextafter(values, np.float32(np.inf)),
        ),
        axis=-1,
    )
    source = source[
        np.max(np.abs(source.astype(np.float64)), axis=-1) <= 254 * 2.0**exponent
    ]
    powers = np.full(source.shape[:-1], exponent, np.int16)
    carrier = encode(source, powers, maximum=254)
    assert np.abs(carrier.astype(np.int32)).max() <= 1016
    for shift in (2, 3):
        expected = np.rint(
            np.ldexp(source.astype(np.float64), 2 - exponent - shift)
        ).astype(np.int16)
        np.testing.assert_array_equal(
            round_shift(carrier, shift, maximum=254), expected
        )


@pytest.mark.parametrize("exponent", [-125, 0, 120])
def test_every_finite_bf16_pattern_in_extended_domain(exponent):
    values = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
    values = values[np.isfinite(values)]
    values = values[np.abs(values.astype(np.float64)) <= 254 * 2.0**exponent, None]
    carrier = encode(values, np.full(len(values), exponent, np.int16), maximum=254)
    for shift in (2, 3):
        expected = np.rint(
            np.ldexp(values.astype(np.float64), 2 - exponent - shift)
        ).astype(np.int16)
        np.testing.assert_array_equal(
            round_shift(carrier, shift, maximum=254), expected
        )


def test_new_domain_is_explicit_and_does_not_weaken_old_queries():
    source = np.array([[254]], np.float32)
    powers = np.zeros(1, np.int16)
    with pytest.raises(ValueError):
        encode(source, powers)
    carrier = encode(source, powers, maximum=254)
    with pytest.raises(ValueError):
        round_shift(carrier, 2)
    with pytest.raises(ValueError):
        encode(np.nextafter(source, np.float32(np.inf)), powers, maximum=254)
    for maximum in (True, 255, 512):
        with pytest.raises(ValueError):
            encode(source, powers, maximum=maximum)


def test_rounding_the_fine_code_does_not_replace_the_shared_carrier():
    source = np.array([[np.nextafter(np.float32(1), np.float32(np.inf))]], np.float32)
    carrier = encode(source, np.zeros(1, np.int16), maximum=254)
    fine = round_shift(carrier, 2, maximum=254)
    coarse = round_shift(carrier, 3, maximum=254)
    assert fine.item() == 1 and coarse.item() == 1
    assert np.rint(fine.astype(np.float64) / 2).item() == 0
