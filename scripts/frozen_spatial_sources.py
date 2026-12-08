"""Read hash-bound captured patches without opening any model checkpoint."""

import json

import numpy as np

from array_evidence_audit import digest


def patches(root, work_path):
    work = json.loads(work_path.read_text())
    assert work["status"] == "complete"
    for capture_index, parent in enumerate(work["captures"]):
        path = root / parent["report"]
        assert digest(path) == parent["sha256"]
        capture = json.loads(path.read_text())
        for record in work["operators"]:
            if record["capture"] != capture_index:
                continue
            original = next(
                o for o in capture["operators"] if o["layer"] == record["layer"]
            )
            # Capture attachments are relative to their report directory.
            source = path.parent / original["arrays"]
            source.resolve().relative_to(root.resolve())
            assert (
                digest(source)
                == original["arrays_sha256"]
                == record["source_arrays_sha256"]
            )
            with np.load(source, allow_pickle=False) as archive:
                yield (
                    dict(
                        capture=capture_index,
                        layer=original["layer"],
                        source_arrays=str(source.relative_to(root)),
                        source_arrays_sha256=original["arrays_sha256"],
                    ),
                    archive["patches"],
                )
