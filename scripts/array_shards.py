"""Bounded immutable NPZ chunks for complete experimental source traces."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from array_evidence_audit import digest


@dataclass
class ArrayShardWriter:
    directory: Path
    prefix: str
    maximum_bytes: int = 100 * 1024**2
    descriptors: list = field(default_factory=list, init=False)

    def flush(self, values):
        """Clear the caller's live dictionary only after a complete sized write.

        Oversized/failed chunks remain on disk as failed evidence; a smaller
        chunk interval must be selected for a separate fresh campaign.
        """
        if not values:
            return
        if (
            not self.prefix
            or Path(self.prefix).name != self.prefix
            or self.prefix in (".", "..")
        ):
            raise ValueError("a plain nonempty shard prefix is required")
        target = (
            self.directory / f"{self.prefix}-sources-{len(self.descriptors):03d}.npz"
        )
        with target.open("xb") as stream:
            np.savez_compressed(stream, **values)
        if target.stat().st_size >= self.maximum_bytes:
            raise ValueError(
                "source shard exceeds the artifact limit; use fewer images per shard"
            )
        self.descriptors.append(
            {"arrays": target.name, "arrays_sha256": digest(target)}
        )
        values.clear()
