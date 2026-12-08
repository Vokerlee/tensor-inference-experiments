"""Cohort-independent source-code/scale proof, never a hardware observer."""

import hashlib
import json


def row_hashes(statistics):
    if not statistics:
        raise ValueError("nonempty current source statistics required")
    first = statistics[0]
    count = len(
        first["orbits"][0]["row_identities"]
        if "orbits" in first
        else first["row_identities"]
    )
    if count < 1:
        raise ValueError("nonempty source rows required")
    hashes = [hashlib.sha256() for _ in range(count)]
    for group in statistics:
        records = (
            [
                (orbit["coordinate"], orbit["row_identities"])
                for orbit in group["orbits"]
            ]
            if "orbits" in group
            else [(None, group["row_identities"])]
        )
        for coordinate, rows in records:
            if len(rows) != count:
                raise ValueError("complete code/scale row identities required")
            for state, identity in zip(hashes, rows, strict=True):
                state.update(
                    json.dumps(
                        (group["channel_start"], coordinate, identity),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                )
    return [state.hexdigest() for state in hashes]


class RowIdentityLedger:
    """Hash rows in global region order; retain compact per-layer fingerprints."""

    def __init__(self):
        self._states = {}
        self._counts = {}

    def collect(self, layer, start, statistics, *, strip=True):
        if (
            not isinstance(layer, str)
            or not layer
            or type(start) is not int
            or start != self._counts.get(layer, 0)
        ):
            raise ValueError("contiguous unique current region coverage required")
        identities = row_hashes(statistics)
        state = self._states.setdefault(layer, hashlib.sha256())
        for identity in identities:
            state.update(bytes.fromhex(identity))
        self._counts[layer] = start + len(identities)
        if strip:
            for group in statistics:
                for record in group["orbits"] if "orbits" in group else (group,):
                    del record["row_identities"]

    def finish(self, expected_regions):
        if self._counts != expected_regions:
            raise ValueError("complete per-layer current region coverage required")
        return {
            layer: dict(regions=self._counts[layer], sha256=state.hexdigest())
            for layer, state in self._states.items()
        }
