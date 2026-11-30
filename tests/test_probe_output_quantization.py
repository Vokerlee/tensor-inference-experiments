"""The traced integer partials must correspond to the declared convolution."""

from pathlib import Path
import sys

import torch
import torch.nn.functional as functional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_output_quantization import partials


def test_exactly_represented_tensors_match_independent_convolution_with_tail():
    generator = torch.Generator().manual_seed(743)
    source = torch.randint(-7, 8, (2, 17, 4, 5), generator=generator).float()
    weights = torch.randint(-7, 8, (9, 17, 3, 3), generator=generator).float()
    result, metadata = partials(source, weights, 128)
    expected = functional.conv2d(source.double(), weights.double(), padding=1).flatten(2).transpose(1, 2)
    torch.testing.assert_close(result.sum(1).double(), expected, rtol=0, atol=0)
    assert list(result.shape) == [2, 2, 20, 9]
    assert metadata["original_reduction"] == 153
    assert metadata["padded_reduction"] == 256
