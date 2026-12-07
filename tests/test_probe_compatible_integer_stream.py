from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.mark.parametrize("channels,outputs", [(257, 3), (7, 129)])
def test_actual_digit_stream_matches_materialized_operator_with_k_and_n_tails(
    channels, outputs
):
    from array_evidence_audit import array_identity
    from probe_compatible_integer_modes import replay as materialized
    from probe_compatible_integer_stream import replay

    rng = np.random.default_rng(channels)
    patches = rng.normal(size=(1, channels, 6, 6)).astype(np.float32)
    weights = rng.normal(size=(outputs, channels, 3, 3)).astype(np.float32)
    bias = rng.normal(size=outputs).astype(np.float32)
    previous, groups, source = materialized(patches, weights, bias, accumulator_bits=32)
    old = dict(
        source=source,
        groups=groups,
        output_identity=array_identity(previous["winograd"]),
    )
    output, checked, panels = replay(patches, weights, bias, old)
    np.testing.assert_array_equal(
        output.view(np.uint32), previous["winograd"].view(np.uint32)
    )
    assert len(checked) == ((channels + 255) // 256) * ((outputs + 127) // 128)
    assert len(panels) == (outputs + 127) // 128
