from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compact_range_carry_source import prepare
from post_affine_control import encode as coarse_encode
from probe_affine_shared_refinement import coefficients
from range_carry_precision import select
from winograd_precision_control import encode as symmetric_encode


def test_transform_matches_original_compact_hybrid_source_codes_and_headers():
    rng = np.random.default_rng(42)
    bits = rng.normal(size=(1, 256, 6, 6)).astype(np.float32).view(np.uint32)
    patches = (bits & np.uint32(0xFFFF0000)).view(np.float32)
    cache = prepare(patches, im2col_reserve_bytes=0)
    source = coefficients(patches)
    selection = select(
        source,
        coarse_encode(source, mode="zero-point8"),
        symmetric_encode(source, 9),
        threshold=4,
        gain=1.0,
    )
    decoded = np.empty(256, np.int32)
    for p in range(16):
        for u in range(4):
            step, center = cache.decode(p, u, 0, decoded)
            np.testing.assert_array_equal(decoded, selection.codes[p, u])
            assert step.view(np.uint32) == selection.steps[p, u].view(np.uint32)
            assert center == selection.centers[p, u]
