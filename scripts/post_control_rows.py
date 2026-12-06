"""Compact offline row diagnostics with exact software-batch provenance.

Degree traces preserve current source decisions, not whole FP32 activation
copies. Candidate K256 degree includes256 and therefore requires U16.
"""

from collections import defaultdict

import numpy as np

from array_evidence_audit import array_identity, digest


class Recorder:
    def __init__(self, *, fields=None):
        self.batches = defaultdict(list)
        self.fields = fields or (
            ("selected_degree", np.uint8),
            ("candidate_degree", np.uint16),
            ("live", np.uint8),
        )
        if len({name for name, _ in self.fields}) != len(self.fields) or not {
            "selected_degree",
            "candidate_degree",
            "live",
        } <= {name for name, _ in self.fields}:
            raise ValueError(
                "unique row fields including degrees and occupancy required"
            )

    def add(self, layer, locations, rows):
        if not rows:
            return
        copied = []
        for row in rows:
            saved = dict(channel_start=row["channel_start"])
            for name, dtype in self.fields:
                value = row[name]
                if value.dtype != dtype or value.shape != (16, 4 * len(locations)):
                    raise ValueError(
                        "matching sixteen-plane compact row arrays required"
                    )
                saved[name] = value.copy()
            if (
                np.any(saved["selected_degree"] > 8)
                or np.any(saved["candidate_degree"] > 256)
                or np.any(saved["live"] > 1)
            ):
                raise ValueError("bounded degrees and binary occupancy required")
            copied.append(saved)
        self.batches[layer].append(
            dict(locations_yx=[list(p) for p in locations], groups=copied)
        )

    def save(self, path, names):
        arrays, index = {}, []
        if set(self.batches) != set(names):
            raise ValueError("every selected layer must have row evidence")
        for i, name in enumerate(names):
            batches = self.batches[name]
            starts = [g["channel_start"] for g in batches[0]["groups"]]
            if any(
                [g["channel_start"] for g in b["groups"]] != starts for b in batches
            ):
                raise ValueError("source groups must preserve batch order")
            record = dict(
                layer=name,
                batches=[
                    dict(
                        locations_yx=b["locations_yx"],
                        windows=4 * len(b["locations_yx"]),
                    )
                    for b in batches
                ],
                groups=[],
            )
            for j, first in enumerate(starts):
                group = dict(channel_start=first, arrays={})
                for field, _ in self.fields:
                    value = np.concatenate(
                        [b["groups"][j][field] for b in batches], axis=1
                    )
                    key = f"layer{i}_group{first}_{field}"
                    arrays[key] = value
                    group["arrays"][field] = dict(
                        key=key, identity=array_identity(value)
                    )
                record["groups"].append(group)
            index.append(record)
        np.savez_compressed(path, **arrays)
        return dict(
            arrays=path.name,
            arrays_sha256=digest(path),
            layers=index,
            scope="offline compact source rows; batch/tile-major order retained, not a physical queue or source cache",
        )
