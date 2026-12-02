"""Offline matched-routing controls, never a deployed adaptive policy.

Only saved choices are replayed. Current activations, quantization and observer
estimates must still execute. Container checks, CPU comparisons and replay
storage are evaluation overhead and provide no hardware-efficiency claim.
"""

from copy import deepcopy
import hashlib
from math import isfinite
from pathlib import Path

import numpy as np
import torch


SCOPE = "offline reference choices; current source encodings and observers remain live"


class ReferenceCall:
    """Consume exactly one recorded call in arbitrary current batch partitions."""

    def __init__(self, row, mask, index):
        self.row = row
        self.mask = mask
        self.index = index
        self.position = 0
        self.disagreements = 0
        self.finished = False

    def __call__(self, live):
        if (
            self.finished
            or live.ndim != 1
            or live.dtype != torch.bool
            or not len(live)
            or self.position + len(live) > len(self.mask)
        ):
            raise ValueError("unconsumed matching boolean reference choices required")
        end = self.position + len(live)
        chosen = torch.from_numpy(self.mask[self.position : end].copy()).to(live.device)
        self.disagreements += int(torch.count_nonzero(chosen != live))
        self.position = end
        return chosen

    def finish(self, output_shape):
        if (
            self.finished
            or self.position != len(self.mask)
            or list(output_shape) != self.row["output_shape"]
        ):
            raise ValueError("complete reference regions and matching output required")
        self.finished = True
        return {
            "mode": "offline-reference",
            "reference_call": self.index,
            "reference_decisions": self.row["decisions"],
            "reference_decisions_sha256": self.row["decisions_sha256"],
            "regions_different_from_live_rule": self.disagreements,
            "scope": SCOPE,
        }


class ReferencePolicy:
    """Bind replay to a completed same-campaign materialized shared-bank case."""

    def __init__(self, case, directory):
        if (
            case.get("status") != "complete"
            or case.get("mode") != "auto"
            or not case.get("case", "").endswith("-shared-bank")
            or case.get("inverse_schedule") == "plane-spatial"
            or case.get("reference_policy") is not None
            or not isfinite(case.get("margin", float("nan")))
            or case["margin"] <= 0
        ):
            raise ValueError(
                "complete live materialized shared-bank reference required"
            )
        self.case = deepcopy(case)
        self.directory = Path(directory).resolve()
        self.expected = [
            index for index, row in enumerate(self.case["calls"]) if "decisions" in row
        ]
        if not self.expected:
            raise ValueError("nonempty recorded reference policy required")
        self.position = 0
        self.active = None

    def for_call(self, layer, input_shape, index):
        if (
            self.active is not None
            and not self.active.finished
            or self.position >= len(self.expected)
            or index != self.expected[self.position]
        ):
            raise ValueError("reference call order or previous completion differs")
        row = self.case["calls"][index]
        if row["layer"] != layer or row["input_shape"] != list(input_shape):
            raise ValueError("reference layer or input geometry differs")
        relative = Path(row["decisions"])
        path = (self.directory / relative).resolve()
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not path.is_relative_to(self.directory)
        ):
            raise ValueError("reference decisions must stay within the campaign")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["decisions_sha256"]:
            raise ValueError("reference decision container changed")
        with np.load(path, allow_pickle=False) as archive:
            mask = archive["selected_sfc46"].copy()
            baseline = archive["estimated_f2"]
            candidate = archive["estimated_sfc46"]
            if (
                mask.dtype != np.bool_
                or mask.shape != (row["regions"],)
                or baseline.shape != mask.shape
                or candidate.shape != mask.shape
                or baseline.dtype != np.float32
                or candidate.dtype != np.float32
            ):
                raise ValueError(
                    "complete boolean reference and FP32 estimates required"
                )
            expected = (
                np.isfinite(baseline)
                & np.isfinite(candidate)
                & (baseline >= 0)
                & (candidate >= 0)
                & (candidate <= self.case["margin"] * baseline)
            )
            if not np.array_equal(mask, expected):
                raise ValueError("reference choices differ from their live estimates")
        self.active = ReferenceCall(row, mask, index)
        self.position += 1
        return self.active

    def finish(self, calls):
        if (
            self.position != len(self.expected)
            or self.active is None
            or not self.active.finished
            or len(calls) != len(self.case["calls"])
        ):
            raise ValueError("complete reference call coverage required")
        for before, after in zip(self.case["calls"], calls):
            for key in ("layer", "input_index", "input_shape", "output_shape"):
                if before[key] != after[key]:
                    raise ValueError("reference campaign geometry differs")
        return {
            "mode": "offline-reference",
            "reference_case": self.case["case"],
            "replayed_calls": self.position,
            "scope": SCOPE,
        }
