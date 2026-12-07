import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from packet_layout_capture import capture
from ragged_affine_projection import prepare_weights, project


def test_layout_capture_indexes_each_projection_and_contains_only_statistics(tmp_path):
    rng = np.random.default_rng(814)
    values = torch.from_numpy(rng.standard_normal((3, 320), dtype=np.float32))
    weights = prepare_weights(rng.standard_normal((137, 320), dtype=np.float32))
    path = tmp_path / "layouts.jsonl.gz"
    with capture(path) as factory:
        for _ in range(2):
            project(values, weights, bits=9, receiver=factory())
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    assert [(r["projection"], r["context"]) for r in rows] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    for row in rows:
        assert len(row["controls"]) == 17
        for record in row["controls"].values():
            assert len(record["compact_row_bytes"]) == 3
            assert "payload" not in record and "codes" not in record
