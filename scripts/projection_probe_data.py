"""Validated captured projection data and a fixed POT/INT8 numerical baseline."""

import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest


def load_capture(directory):
    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text())
    if (
        report["status"] != "complete"
        or not report["read_only_capture_matches_native_bytes"]
    ):
        raise ValueError("complete byte-checked native capture required")
    if (
        len(report["calls"]) != 2 * report["block_count"]
        or len(report["weights"]) != report["block_count"]
    ):
        raise ValueError(
            "capture does not cover the configured two-step block sequence"
        )
    return report


def arrays(directory, record):
    shards = record.get("array_shards", [])
    if not isinstance(shards, list):
        raise ValueError("array shards must be a descriptor list")
    result, paths = {}, set()
    for descriptor in (record, *shards):
        relative = Path(descriptor["arrays"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("array path escapes the supplied capture directory")
        if relative in paths:
            raise ValueError("duplicate array container")
        paths.add(relative)
        path = Path(directory) / relative
        if digest(path) != descriptor["arrays_sha256"]:
            raise ValueError("preserved captured array container changed")
        with np.load(path, allow_pickle=False) as data:
            if (
                len(set(data.files)) != len(data.files)
                or set(data.files) & result.keys()
            ):
                raise ValueError("duplicate array key across containers")
            result.update({key: data[key] for key in data.files})
    return result


def pot_steps(values, axis):
    """Smallest binary step containing symmetric INT8 codes, with explicit zeros."""
    values = np.asarray(values, dtype=np.float64)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("nonempty finite source values required")
    maximum = np.max(np.abs(values), axis=axis)
    ratio = maximum / 127
    fraction, exponent = np.frexp(ratio)
    exponent = exponent - (fraction == 0.5)
    steps = np.where(maximum > 0, np.ldexp(np.ones_like(ratio), exponent), 1.0)
    if (
        not np.isfinite(steps).all()
        or np.any(steps <= 0)
        or np.any(maximum > 127 * steps)
    ):
        raise ValueError("POT source grid outside the finite FP64 containment domain")
    return steps, maximum > 0


def fixed_weight(weight, *, group=256, panel=128):
    """Prepare data-independent W8/POT per K group and physical N panel."""
    value = np.asarray(weight, dtype=np.float64)
    if value.ndim != 2 or min(value.shape) < 1 or group < 1 or panel < 1:
        raise ValueError("nonempty[K,N] weights and positive geometry required")
    result = np.empty_like(value)
    exponents = np.empty(
        ((len(value) + group - 1) // group, (value.shape[1] + panel - 1) // panel),
        dtype=np.int16,
    )
    for ki, start in enumerate(range(0, len(value), group)):
        for ni, left in enumerate(range(0, value.shape[1], panel)):
            part = value[start : start + group, left : left + panel]
            step, _ = pot_steps(part, axis=None)
            codes = np.rint(part / step)
            if np.max(np.abs(codes)) > 127:
                raise ValueError("prepared weight exceeds symmetric INT8")
            result[start : start + group, left : left + panel] = codes * step
            exponents[ki, ni] = int(np.frexp(step)[1]) - 1
    return result, exponents


def source_grid(source, *, group=256):
    """Current per-row K-group scales, including a partial final group."""
    source = np.asarray(source, dtype=np.float64)
    if source.ndim != 2 or min(source.shape) < 1 or group < 1:
        raise ValueError("nonempty[M,K] source and positive K group required")
    scales = np.empty((len(source), (source.shape[1] + group - 1) // group))
    active = np.empty(scales.shape, dtype=bool)
    for ki, start in enumerate(range(0, source.shape[1], group)):
        scales[:, ki], active[:, ki] = pot_steps(
            source[:, start : start + group], axis=1
        )
    expanded = np.repeat(scales, group, axis=1)[:, : source.shape[1]]
    return scales, active, expanded


def restore_weights(capture, checkpoint, output):
    """Restore owned weight NPZs from a hash-checked local checkpoint, no download.

    This data conversion needs Torch/safetensors. Later numerical auditors can
    use only NumPy/stdlib against the restored NPZs.
    """
    from safetensors import safe_open

    capture = Path(capture)
    checkpoint = Path(checkpoint)
    output = Path(output)
    report = load_capture(capture)
    relative = "transformer/diffusion_pytorch_model.safetensors"
    model = checkpoint / relative
    if digest(model) != report["checkpoint"]["files_sha256"][relative]:
        raise ValueError("local transformer weight file differs from capture")
    output.mkdir(parents=True, exist_ok=True)
    restored = []
    with safe_open(model, framework="pt", device="cpu") as tensors:
        for record in report["weights"]:
            key = record.get(
                "checkpoint_key",
                f'transformer_blocks.{record["block"]}.ff.conv_point.weight',
            )
            value = tensors.get_tensor(key).float().numpy()[:, :, 0, 0]
            if array_identity(value) != record["weight_identity"]:
                raise ValueError(
                    "local checkpoint weight differs from captured projection"
                )
            path = output / record["arrays"]
            if not path.exists():
                np.savez_compressed(path, weight=value)
            if digest(path) != record["arrays_sha256"]:
                raise ValueError(
                    "restored NPZ bytes differ; preserve existing file and investigate"
                )
            restored.append(
                {
                    "block": record["block"],
                    "arrays": record["arrays"],
                    "sha256": digest(path),
                }
            )
    return restored


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Restore captured projection weight files from a local checkpoint"
    )
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "status": "complete",
                "weights": restore_weights(args.capture, args.checkpoint, args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
