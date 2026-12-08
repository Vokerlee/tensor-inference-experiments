"""Support-only guarantees must hold even for arbitrary nonzero product values."""

from itertools import product
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coherent_zero_components import known_zero


@pytest.mark.parametrize("flags", list(product((False, True), repeat=3)))
def test_sufficient_proof_cannot_infer_unobserved_cancellation(flags):
    real, imag = known_zero(tuple((flag,) for flag in flags))
    for values in product((-7, -1, 1, 7), repeat=3):
        a, b, c = [
            value if live else 0 for value, live in zip(values, flags, strict=True)
        ]
        if real[0]:
            assert a - b == 0
        if imag[0]:
            assert c - a - b == 0
    assert real == (not flags[0] and not flags[1],)
    assert imag == (not any(flags),)


def test_real_rows_and_invalid_support():
    assert known_zero(((True, False),)) == ((False, True),)
    for invalid in (
        (),
        ((True,), (False,)),
        ((1,),),
        ((),),
        ((True,), (False, True), (True,)),
    ):
        with pytest.raises(ValueError):
            known_zero(invalid)
