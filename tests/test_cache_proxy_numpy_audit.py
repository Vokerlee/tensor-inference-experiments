"""Independent original-BF16 rounding decisions match both norm-bound variants."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cache_error_proxy import candidates, select
from cache_proxy_numpy_audit import choices, select as numpy_select


@pytest.mark.parametrize('norm', ['l2', 'linf'])
def test_independent_source_rounding_and_mode_choices_match_without_continuation_codec(norm):
    torch.manual_seed(187253)
    values = torch.randn(100, 128).bfloat16()
    values[0] = 0
    original = values.float().numpy()
    a = candidates(values, norm=norm)
    b = choices(original, (3, 4, 6, 8), norm)
    for tolerance in (.02, .05, .1, .2):
        actual = select(values, a, tolerance)
        expected = numpy_select(original, b, norm, tolerance)
        for left, right in zip(actual, expected):
            np.testing.assert_allclose(left.numpy(), right, rtol=1e-12, atol=1e-12)
