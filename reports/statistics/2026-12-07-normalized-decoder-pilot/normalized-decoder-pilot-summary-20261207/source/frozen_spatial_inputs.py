"""Read hash-bound captured convolution inputs and already cached BF16 weights."""

import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

from array_evidence_audit import digest
from experiment_evidence import local_checkpoint


def operators(root: Path, work_path: Path):
    work = json.loads(work_path.read_text())
    assert work["status"] == "complete"
    for capture_index, parent in enumerate(work["captures"]):
        path = root / parent["report"]
        assert digest(path) == parent["sha256"]
        capture = json.loads(path.read_text())
        checkpoint = parent["checkpoint"]
        folder = local_checkpoint(checkpoint["repository"], checkpoint["revision"])
        weight_path = folder / "vae/diffusion_pytorch_model.safetensors"
        assert (
            digest(weight_path)
            == checkpoint["files_sha256"]["vae/diffusion_pytorch_model.safetensors"]
        )
        with safe_open(weight_path, framework="pt", device="cpu") as archive:
            for record in [
                o for o in work["operators"] if o["capture"] == capture_index
            ]:
                original = next(
                    o for o in capture["operators"] if o["layer"] == record["layer"]
                )
                source_path = path.parent / original["arrays"]
                assert (
                    digest(source_path)
                    == original["arrays_sha256"]
                    == record["source_arrays_sha256"]
                )
                prefix = "decoder." + original["layer"]
                weight = (
                    archive.get_tensor(prefix + ".weight").bfloat16().float().numpy()
                )
                # The historical identity hashes the contiguous bytes only.
                assert (
                    hashlib.sha256(weight.tobytes()).hexdigest()
                    == original["weight_fp32_sha256"]
                )
                bias = None
                if original["bias_fp32_sha256"] is not None:
                    bias = (
                        archive.get_tensor(prefix + ".bias").bfloat16().float().numpy()
                    )
                    assert (
                        hashlib.sha256(bias.tobytes()).hexdigest()
                        == original["bias_fp32_sha256"]
                    )
                with np.load(source_path, allow_pickle=False) as data:
                    yield dict(
                        capture=capture_index,
                        layer=original["layer"],
                        source_arrays=str(source_path.relative_to(root)),
                        source_arrays_sha256=original["arrays_sha256"],
                        weight_fp32_sha256=original["weight_fp32_sha256"],
                        bias_fp32_sha256=original["bias_fp32_sha256"],
                    ), data, weight, bias
