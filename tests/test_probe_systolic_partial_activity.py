from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_complete_probe_matches_direct_integer_oracle_and_same_precision_counts():
    import torch

    from array_evidence_audit import array_identity
    from probe_systolic_partial_activity import measure
    from winograd_error_observer import subtile_inputs
    from winograd_precision_control import encode

    generator = np.random.default_rng(92)
    patches = generator.standard_normal((1, 2, 6, 6), dtype=np.float32)
    source = subtile_inputs(torch.from_numpy(patches), 2).numpy()
    fine = encode(source, 9)
    weights = generator.integers(1, 127, size=(16, 2, 3), dtype=np.int16).astype(
        np.int8
    )
    high = (fine.codes + 128) // 256
    low = fine.codes - 256 * high
    low_rows = int(np.any(low != 0, axis=-1).sum())
    high_rows = int(np.any(high != 0, axis=-1).sum())
    corrections = int(np.count_nonzero(high))
    oracle = (fine.codes.astype(np.int64) @ weights.astype(np.int64)).astype(np.int32)
    golden = dict(
        source_codes=array_identity(fine.codes),
        source_steps=array_identity(fine.steps),
        integer_output_identity=array_identity(oracle),
        matrix_low_vectors=low_rows,
        sparse_correction_vectors=high_rows,
        padded_vector_correction_steps=corrections,
    )
    cases, groups = measure(
        {"patches": patches},
        [(weights, np.ones((16, 3), np.float32))],
        {"groups": [golden]},
    )
    assert len(cases) == 24 and groups[0]["exact_historical_match"]
    for case in cases:
        counts = case["counters"]
        only_low = case["configuration"]["schedule"] == "low-only"
        assert counts["tokens"] == low_rows + (0 if only_low else high_rows)
        assert counts["coalesced_output_frames"] == low_rows
        assert counts["vpu_weight_row_bytes"] == (128 * corrections if only_low else 0)
