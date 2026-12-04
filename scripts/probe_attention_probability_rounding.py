"""Capture sampled native DINOv3 probability/value products on bounded CPU runs.

Policies are local numerical controls, never substituted into the model. Prefix
rounding and value centering are known baselines, not a claimed new algorithm.
"""

import argparse
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
import timm
import torch
from torch.nn import functional as F

from array_evidence_audit import digest, scalar_metrics
from attention_probability_rounding import controls
from experiment_evidence import local_checkpoint, save_report, source_provenance
from modern_models import VISION, vision


ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--image-size", type=int, action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    try:
        args.output.relative_to(ROOT)
    except ValueError:
        parser.error("output must be inside the experiments repository")
    sizes = args.image_size or [256, 512]
    if any(size < 16 or size % 16 for size in sizes):
        parser.error("image sizes must be positive multiples of 16")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        parser.error("HF_HUB_OFFLINE=1 and an existing pinned checkpoint required")
    local_checkpoint(*VISION["dinov3-small"])
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "attention_probability_rounding.py",
            "fp8_reference_audit.py",
            "modern_models.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    model, data, checkpoint = vision("dinov3-small", device="cpu", dtype=torch.float32)
    original = F.scaled_dot_product_attention
    all_runs = []
    for size in sizes:
        configuration = dict(data.configuration, input_size=(3, size, size))
        transform = timm.data.create_transform(**configuration, is_training=False)
        with Image.open(args.image) as image:
            values = transform(image.convert("RGB")).unsqueeze(0)
        arrays, records = {}, []
        call_id = 0

        def capture(q, k, v, *args, **kwargs):
            nonlocal call_id
            if (
                args
                or kwargs.get("attn_mask") is not None
                or kwargs.get("is_causal", False)
            ):
                raise ValueError("this control supports unmasked ordinary MHA only")
            if kwargs.get("dropout_p", 0) != 0 or kwargs.get("enable_gqa", False):
                raise ValueError("inference ordinary MHA required")
            if (
                q.shape[0] != 1
                or q.shape[:2] != k.shape[:2]
                or k.shape[:2] != v.shape[:2]
            ):
                raise ValueError("batch-one matching heads required")
            selected = np.unique(np.linspace(0, q.shape[-2] - 1, 4, dtype=int))
            scale = kwargs.get("scale")
            if scale is None:
                scale = 1 / math.sqrt(q.shape[-1])
            scores = (q[:, :, selected] @ k.transpose(-2, -1)) * scale
            probability = torch.softmax(scores, dim=-1)[0].float().cpu().numpy()
            value = v[0].float().cpu().numpy()
            for head, (p, vv) in enumerate(zip(probability, value, strict=True)):
                prefix = f"call{call_id}-head{head}"
                arrays[prefix + "-p"] = p
                arrays[prefix + "-v"] = vv
                outputs, masses = controls(p, vv, group=64)
                for mode, output in outputs.items():
                    arrays[prefix + "-" + mode] = output
                for mode, mass in masses.items():
                    arrays[prefix + "-mass-" + mode] = mass
                records.append(
                    dict(
                        prefix=prefix,
                        call=call_id,
                        head=head,
                        query_rows=selected.tolist(),
                        q_shape=list(q.shape),
                        k_shape=list(k.shape),
                        v_shape=list(v.shape),
                        modes={
                            mode: dict(
                                against_native=scalar_metrics(
                                    output, outputs["native"]
                                ),
                                against_fixed_value8=scalar_metrics(
                                    output, outputs["value8"]
                                ),
                            )
                            for mode, output in outputs.items()
                        },
                    )
                )
            call_id += 1
            return original(q, k, v, *args, **kwargs)

        F.scaled_dot_product_attention = capture
        try:
            output = model(values).float().cpu().numpy()
        finally:
            F.scaled_dot_product_attention = original
        arrays["native-model-descriptor"] = output
        path = args.output / f"resolution-{size}.npz"
        np.savez_compressed(path, **arrays)
        all_runs.append(
            dict(
                image_size=size,
                preprocessing=configuration,
                calls=call_id,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
                records=records,
            )
        )
        print(size, "calls", call_id, "sampled head cases", len(records), flush=True)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            checkpoint=checkpoint,
            torch=torch.__version__,
            image=dict(name=args.image.name, sha256=digest(args.image)),
            runs=all_runs,
            limitations=[
                "One reused image, sampled query rows, no population task or generation quality",
                "Only native model forwards; local controls never alter model trajectories",
                "FP32 explicit QK/softmax samples may differ from native fused SDPA arithmetic",
                "FP64 local products are numerical oracles, not target accumulation",
                "All modes use identical per-K64 per-channel dynamic INT8 V controls",
                "P uses per-query/per-K64 max scale; E4M3 is a strong block-scaled numerical control",
                "Prefix8 resets each K64 group and needs a carry/prefix implementation",
                "Centering uses actual mass residual and mean reconstructed V per group",
                "No target cycle/energy, autonomous width decision or novelty claim",
            ],
        ),
    )


if __name__ == "__main__":
    main()
