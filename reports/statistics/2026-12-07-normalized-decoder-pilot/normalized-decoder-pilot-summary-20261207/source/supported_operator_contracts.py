"""Bind existing full-model support metadata to frozen raw/producer arithmetic.

No network/weights are loaded. The old serialized mask is checked against its
algebra and the current support recognizer hash. Frozen codes must independently
be zero for declared inactive planes in both representations. This is linkage,
not new full-network validation or shape-only inference of semantic support.
"""

import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from archive_selective_reference_evidence import attachment_paths
from array_evidence_audit import digest


def load_complete(path):
    data = path.read_bytes()
    document = json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)
    assert document["status"] == "complete"
    return document


def nearest_mask():
    b = np.array([[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]], np.int32)
    expansion = np.eye(3, dtype=np.int32)[[0, 1, 1, 2]]
    active = np.any(b @ expansion != 0, axis=1)
    return np.outer(active, active).reshape(-1).tolist()


def zero_identity(identity):
    return sha256(
        np.zeros(identity["shape"], dtype=np.dtype(identity["dtype"])).tobytes()
    ).hexdigest()


def bind(root, raw_path, support_path, column_path):
    raw = load_complete(raw_path)
    support = load_complete(support_path)
    column = load_complete(column_path)
    assert (
        len(raw["operators"]) == 24
        and column["full_48_operator_coverage"]
        and len(column["operators"]) == 48
    )
    assert (
        column["settings"]["column_cache"] and column["settings"]["zero_aware_headers"]
    )
    assert raw["captured_shapes"]["sha256"] == column["work_report_sha256"]
    assert column["source_sha256"]["producer_zero_headers.py"] == digest(
        root / "scripts/producer_zero_headers.py"
    )
    for capture in raw["captured_shapes"]["captures"]:
        a, b = capture["checkpoint"], support["checkpoint"]
        assert all(a[k] == b[k] for k in ("repository", "revision"))
        assert all(
            b["files_sha256"][name] == value
            for name, value in a["files_sha256"].items()
        )
    assert support["source_sha256"]["winograd_support.py"] == digest(
        root / "scripts/winograd_support.py"
    )
    case = next(
        c for c in support["cases"] if c["case"] == "int8-k256-a4-support-shift"
    )
    assert support_path.parent.name == "winograd-support-decoder-discovery-20261124"
    capsule = support_path.parent.parent
    attachments = attachment_paths(capsule)
    key = Path(case["geometry"]).relative_to("results").as_posix()
    geometry = attachments[key]
    assert digest(geometry) == case["geometry_sha256"]
    preparation = {e["layer"]: e for e in case["weight_preparation"]}
    masks = {}
    with np.load(geometry, allow_pickle=False) as archive:
        for entry in raw["operators"]:
            record = preparation[entry["layer"]]
            if record["active_transform_planes"] == 16:
                mask = [True] * 16
            else:
                assert record["active_transform_planes"] == 9 and record["tile"] == 2
                data = archive[record["array_prefix"] + ".active_planes"]
                assert data.dtype == np.bool_ and data.shape == (16,)
                mask = data.tolist()
                assert mask == nearest_mask()
            masks[entry["layer"]] = mask
    stream_path = root / raw["stream_proof"]["report"]
    assert digest(stream_path) == raw["stream_proof"]["sha256"]
    stream = load_complete(stream_path)
    assert len(stream["operators"]) == 48
    by_producer = {(o["capture"], o["layer"]): o for o in column["operators"]}
    by_raw = {(o["capture"], o["layer"]): o for o in stream["operators"]}
    zero_rows = 0
    for key, op in by_producer.items():
        other = by_raw[key]
        mask = masks[op["layer"]]
        assert op["source_arrays_sha256"] == other["source_arrays_sha256"]
        for row in other["columns"]:
            if not mask[4 * row["coordinate"] + row["column"]]:
                assert row["codes"]["sha256"] == zero_identity(row["codes"])
        for row in op["partials"]:
            if not mask[row["plane"]]:
                assert row["source_codes"]["sha256"] == zero_identity(
                    row["source_codes"]
                )
                assert row["issued_vectors"] == 0
                assert row["presence_histogram"][0] == sum(row["presence_histogram"])
                zero_rows += row["presence_histogram"][0]
    shapes = {p["shape_key"]: p["shape"] for p in raw["profiles"]}
    contracts = {}
    operators = []
    for entry in raw["operators"]:
        mask = masks[entry["layer"]]
        word = sum(int(v) << i for i, v in enumerate(mask))
        key = entry["shape"] + f"-mask{word:04x}"
        if key not in contracts:
            contracts[key] = dict(
                shape_key=entry["shape"],
                shape=shapes[entry["shape"]],
                active_planes=mask,
                layers=[],
            )
        contracts[key]["layers"].append(entry["layer"])
        operators.append(dict(layer=entry["layer"], contract=key))
    evidence = dict(
        raw_report=str(raw_path.resolve().relative_to(root)),
        raw_sha256=digest(raw_path),
        support_report=str(support_path.resolve().relative_to(root)),
        support_sha256=digest(support_path),
        support_geometry=str(geometry.resolve().relative_to(root)),
        support_geometry_sha256=digest(geometry),
        column_report=str(column_path.resolve().relative_to(root)),
        column_sha256=digest(column_path),
        raw_stream_report=str(stream_path.relative_to(root)),
        raw_stream_sha256=digest(stream_path),
        frozen_producer_inactive_rows_verified=zero_rows,
    )
    return dict(contracts=contracts, operators=operators, evidence=evidence)
