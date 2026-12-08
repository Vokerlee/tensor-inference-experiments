"""Offline counterfactual routing control, never a deployed precision policy.

Reuses saved Boolean choices while current inputs/scales/codes are recomputed.
It isolates discrete routing feedback from other propagation, without assuming
that fixed routing preserves tensor values or makes arithmetic errors disappear.
"""

import gzip
import json

import numpy as np

from array_evidence_audit import digest


class DecisionReplay:
    def __init__(self, path, *, case, axis):
        report = json.loads(path.read_text())
        if (
            report["status"] != "complete"
            or report["axis"] != axis
            or not any(
                c["case"] == case and c["status"] == "complete" for c in report["cases"]
            )
        ):
            raise ValueError("complete same-axis decision reference required")
        headers = path.parent / report["headers"]
        if digest(headers) != report["headers_sha256"]:
            raise ValueError("decision header container changed")
        self.records = {}
        self.seen = set()
        self.report = report
        self.metadata = dict(
            case=case,
            parent_sha256=digest(path),
            headers_sha256=digest(headers),
            kind="offline counterfactual routing; current source scales/codes still recomputed",
        )
        with gzip.open(headers, "rt") as stream:
            for line in stream:
                record = json.loads(line)
                if record["case"] != case:
                    continue
                key = (record["layer"], record["batch_start"])
                if key in self.records:
                    raise ValueError("duplicate routing batch")
                flags = {}
                for group in record["groups"]:
                    value = np.asarray(group["admitted"])
                    if (
                        value.dtype != bool
                        or value.ndim != 2
                        or value.shape[0] != 4
                        or group["channel_start"] in flags
                    ):
                        raise ValueError("unambiguous Boolean decisions required")
                    value.flags.writeable = False
                    flags[group["channel_start"]] = value
                self.records[key] = (record["locations_yx"], flags)
        if not self.records:
            raise ValueError("no matching decisions")

    def lookup(self, layer, batch_start, locations):
        key = (layer, batch_start)
        if key in self.seen or key not in self.records:
            raise ValueError("one matching routing visit per batch required")
        expected, flags = self.records[key]
        if expected != [list(p) for p in locations]:
            raise ValueError("routing geometry differs")
        self.seen.add(key)
        return flags

    def finish(self):
        if self.seen != set(self.records):
            raise ValueError("not all routing batches consumed")
        return dict(**self.metadata, verified_batches=len(self.seen))
