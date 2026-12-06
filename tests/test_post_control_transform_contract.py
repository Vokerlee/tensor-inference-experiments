from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_post_control_batch_receiver import direct_frontend
from raw_winograd_frontends import transform


def test_independent_direct_transform_matches_declared_graph_at_wide_exponents():
    rng = np.random.default_rng(591)
    values = np.ldexp(
        rng.normal(size=(3, 32, 6, 6)).astype(np.float32),
        rng.integers(-24, 17, (3, 32, 6, 6)),
    ).astype(np.float32)
    patches = torch.from_numpy(values).bfloat16().float().numpy()
    actual = transform(patches, "fp32-direct").values
    np.testing.assert_array_equal(
        direct_frontend(patches).view(np.uint32), actual.view(np.uint32)
    )
    legacy = transform(patches, "legacy").values
    assert np.count_nonzero(actual.view(np.uint32) != legacy.view(np.uint32)) > 0
