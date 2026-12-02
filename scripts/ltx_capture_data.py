"""Read hash-bound native LTX region captures without Torch or model loading."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest


@dataclass(frozen=True)
class Capture:
    directory: Path
    report: dict
    parent: Path | None


def attachment(directory, filename, expected):
    relative = Path(filename)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("capture attachment path escapes its declared directory")
    path = directory / relative
    if digest(path) != expected:
        raise ValueError("capture attachment differs from declared hash")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def load(directory, *, parent=None):
    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text())
    if (
        report.get("schema") != 1
        or report.get("kind") != "ltx-native-convolution-capture"
        or report.get("status") != "complete"
        or not isinstance(report.get("calls"), list)
    ):
        raise ValueError("complete native LTX capture schema1 required")
    required = report.get("parent_capture_sha256")
    if (parent is None) != (required is None):
        raise ValueError(
            "a matching weight parent must be supplied exactly when declared"
        )
    if parent is not None:
        parent = Path(parent)
        if digest(parent / "report.json") != required:
            raise ValueError("parent capture report differs from declared identity")
        previous = json.loads((parent / "report.json").read_text())
        if (
            previous.get("status") != "complete"
            or len(previous["calls"]) != len(report["calls"])
            or any(
                previous["checkpoint"][key] != report["checkpoint"][key]
                for key in ("revision", "config_sha256", "weight_sha256")
            )
        ):
            raise ValueError("complete parent checkpoint/call inventory must match")
    return Capture(directory, report, parent)


def call(capture, index):
    if type(index) is not int or not 0 <= index < len(capture.report["calls"]):
        raise ValueError("bounded nonnegative capture call index required")
    row = capture.report["calls"][index]
    if not row["samples"]:
        return row, {}
    data = attachment(capture.directory, row["arrays"], row["arrays_sha256"])
    if capture.parent is not None:
        previous = json.loads((capture.parent / "report.json").read_text())["calls"][
            index
        ]
        if (
            previous["layer"] != row["layer"]
            or previous["weight_sha256"] != row["weight_sha256"]
            or previous["arrays"] != row["parent_weight_arrays"]
            or previous["arrays_sha256"] != row["parent_weight_arrays_sha256"]
        ):
            raise ValueError("call weight ownership differs from the declared parent")
        parent = attachment(
            capture.parent,
            row["parent_weight_arrays"],
            row["parent_weight_arrays_sha256"],
        )
        if "weight" not in parent or not np.array_equal(data["bias"], parent["bias"]):
            raise ValueError("parent must directly own unchanged weights/bias")
        data["weight"] = parent["weight"]
    shapes = {
        "patches": (
            row["samples"],
            row["input_shape"][1],
            *(n + 2 for n in row["tile"]),
        ),
        "native_regions": (row["samples"], row["output_shape"][1], *row["tile"]),
        "positions": (row["samples"], 4),
        "bias": (row["output_shape"][1],),
        "weight": (row["output_shape"][1], row["input_shape"][1], 3, 3, 3),
    }
    if set(data) != set(shapes):
        raise ValueError(
            "sampled call requires exactly source/output/position/weight/bias arrays"
        )
    for key, shape in shapes.items():
        array = data[key]
        expected = np.dtype(np.int64 if key == "positions" else np.float32)
        if (
            array.shape != shape
            or array.dtype != expected
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"invalid captured {key} shape/dtype/values")
    if hashlib.sha256(data["weight"].tobytes()).hexdigest() != row["weight_sha256"]:
        raise ValueError("captured weight array differs from the recorded module")
    return row, data


def baseline(capture):
    row = capture.report["baseline"]
    data = attachment(capture.directory, row["arrays"], row["arrays_sha256"])
    settings = capture.report["settings"]
    shapes = {
        "rgb": (settings["frames"], settings["height"], settings["width"], 3),
        "latent": tuple(row["latent_shape"]),
        "native_output": tuple(row["output_shape"]),
    }
    if set(data) != set(shapes):
        raise ValueError("native baseline requires RGB, latent and decoder output")
    for key, shape in shapes.items():
        expected = np.dtype(np.uint8 if key == "rgb" else np.float32)
        if (
            data[key].shape != shape
            or data[key].dtype != expected
            or not np.isfinite(data[key]).all()
        ):
            raise ValueError("invalid baseline array shape/dtype/values")
    return data
