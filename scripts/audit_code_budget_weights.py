"""Independent fixed-weight artifact audit; no Torch or producer imports.

Checks the declared FP32 divide/RNE quantizer against the pinned safetensors
checkpoint, scale ceilings, zero padding and reconstructed identities. It does
not establish which operands a full model actually consumed.
"""

import numpy as np
from safetensors import safe_open

from array_evidence_audit import array_identity, digest


def require(value, message):
    if not value:
        raise ValueError(message)


def check_vector(source, codes, steps, record):
    n, k = source.shape
    groups = (k + 255) // 256
    require(
        source.dtype == np.float32 and np.isfinite(source).all(),
        "invalid source weight",
    )
    require(
        codes.dtype == np.int8 and codes.shape == (n, groups, 256),
        "invalid weight codes",
    )
    require(
        steps.dtype == np.float32 and steps.shape == (n, groups),
        "invalid weight scales",
    )
    padded = np.zeros((n, groups * 256), dtype=np.float32)
    padded[:, :k] = source
    cells = padded.reshape(n, groups, 256)
    maximum = np.max(np.abs(cells), axis=-1).astype(np.float64)
    exact = np.where(maximum > 0, maximum / 127, 1)
    require(
        np.isfinite(steps).all()
        and (steps >= np.finfo(np.float32).tiny).all()
        and (steps.astype(np.float64) >= exact).all()
        and (np.nextafter(steps, np.float32(-np.inf)).astype(np.float64) < exact).all(),
        "weight scale is not the least normal FP32 upper value",
    )
    expected = np.rint(np.divide(cells, steps[..., None], dtype=np.float32))
    require(
        (expected >= -127).all()
        and (expected <= 127).all()
        and np.array_equal(codes, expected.astype(np.int8)),
        "weight code differs from declared FP32 division and RNE",
    )
    require(not codes.reshape(n, -1)[:, k:].any(), "weight padding is not zero")
    reconstructed = np.multiply(
        codes.astype(np.float32), steps[..., None], dtype=np.float32
    )
    reconstructed = reconstructed.reshape(n, -1)[:, :k].copy()
    for key, value in (
        ("original", source),
        ("codes", codes),
        ("steps", steps),
        ("reconstructed", reconstructed),
    ):
        require(
            array_identity(value) == record[key + "_identity"],
            "weight identity differs: " + key,
        )
    require(record["shape"] == [n, k], "recorded weight shape differs")
    require(
        record["padded_code_bytes"] == codes.nbytes
        and record["fp32_scale_bytes"] == steps.nbytes,
        "weight byte count differs",
    )
    difference = reconstructed.astype(np.float64) - source.astype(np.float64)
    return {
        "values": source.size,
        "groups": n * groups,
        "squared_error": float(np.square(difference).sum()),
    }


def audit_weights(evidence, directory, checkpoint):
    record = evidence.get("weight_quantization")
    enabled = evidence["settings"].get("weights_int8", False)
    require(bool(record) == enabled, "weight setting and artifacts disagree")
    if not record:
        return None
    require(
        record["format"]
        == "per-output-channel-k256-symmetric-int8-upward-fp32-scale-v1"
        and record["group"] == 256
        and record["bits"] == 8,
        "weight format changed",
    )
    path = directory / "fixed-weight-vectors.npz"
    require(
        record["arrays"] == path.name and digest(path) == record["arrays_sha256"],
        "weight archive differs",
    )
    require(
        set(record["layers"]) == set(evidence["eligible_layers"]),
        "weight layer inventory differs",
    )
    result = {}
    with np.load(path, allow_pickle=False) as arrays, safe_open(
        checkpoint / "model.safetensors", framework="numpy"
    ) as weights:
        expected = {
            name + suffix
            for name in record["layers"]
            for suffix in (".codes", ".steps")
        }
        require(set(arrays.files) == expected, "weight array inventory differs")
        for name, layer in record["layers"].items():
            result[name] = check_vector(
                weights.get_tensor(name + ".weight"),
                arrays[name + ".codes"],
                arrays[name + ".steps"],
                layer,
            )
    return {"layers": result, "scope": __doc__, "archive_sha256": digest(path)}
