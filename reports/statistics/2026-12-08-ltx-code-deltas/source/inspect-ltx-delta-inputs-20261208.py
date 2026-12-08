"""Inspect existing inputs only; no model execution or tensor copies on disk."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from array_evidence_audit import digest

root = Path.cwd()
inventory = []
for name in ("ltx-contiguous-block0-20261207", "ltx-contiguous-depth-20261207"):
    report_path = root / "results" / name / "report.json"
    report = json.loads(report_path.read_text())
    assert report["status"] == "complete"
    for call in report["calls"]:
        path = report_path.parent / call["arrays"]
        row = dict(capture=name, step=call["step"], block=call["block"],
                   operation=call["operation"], exists=path.is_file())
        if path.is_file():
            assert digest(path) == call["arrays_sha256"]
            with ZipFile(path) as archive:
                assert archive.namelist() == ["bf16_bits.npy"]
                with archive.open("bf16_bits.npy") as stream:
                    version = np.lib.format.read_magic(stream)
                    assert version == (1, 0)
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            assert list(shape) == call["input_shape"] and not fortran
            assert dtype == np.uint16 and call["anchors_match_bytes"]
            assert call["batch_boundaries"] == [0, shape[1], 2 * shape[1]]
            row.update(shape=list(shape), archive_bytes=path.stat().st_size,
                       one_batch_payload_bytes=int(np.prod(shape[1:])) * 2,
                       sha256=call["arrays_sha256"])
        inventory.append(row)
out = root.parents[1] / ".research-local/autonomous-20261205/ltx-delta-input-inventory-20261208.json"
out.write_text(json.dumps(inventory, indent=2) + "\n")
print(json.dumps(inventory, indent=2))
