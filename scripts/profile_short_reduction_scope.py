"""Measure attention shapes and conditional reduction-segmentation port bounds.

Meta execution loads pinned local configuration only. Bounds describe a proposed
K256/N128 one-byte-input interface, not existing multi-output hardware or energy.
"""

import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from experiment_evidence import local_checkpoint, save_report, source_provenance
from modern_model_geometry import profile_matrices
from modern_models import VISION, vision


ROOT = Path(__file__).resolve().parents[1]


def segment_bound(reduction: int, output_bytes: int) -> int:
    """Independent segments limited by reduction rows, LHS and result bytes.

    Each segment emits 128 scalars; unused result columns remain physical slots.
    Independent taps, state, weight delivery and packing are NOT provided by
    this inequality. Four-byte output limits parallelism to one segment.
    """
    if not 1 <= reduction <= 256 or output_bytes not in (1, 2, 4):
        raise ValueError("K in [1,256] and scalar output size 1/2/4 required")
    return min(256 // reduction, 256 // reduction, 512 // (128 * output_bytes))


def inventory(calls: list[dict], denominator: int) -> dict:
    """Use observed ordinary-MHA shapes, including prefix tokens and N tails."""
    if denominator <= 0 or not calls:
        raise ValueError("positive whole-model MAC inventory and SDPA calls required")
    qk_macs, av_macs = 0, 0
    modes = {width: [0, 0] for width in (4, 2, 1)}
    for call in calls:
        q, k, v = (call[name] for name in ("q", "k", "v"))
        if (
            len(q) != 4
            or len(k) != 4
            or len(v) != 4
            or min(*q, *k, *v) <= 0
            or q[:2] != k[:2]
            or k[:2] != v[:2]
            or q[-1] != k[-1]
            or k[-2] != v[-2]
        ):
            raise ValueError("positive matching ordinary-MHA Q/K/V shapes required")
        batch, heads, rows, reduction = q
        columns = k[-2]
        qk_macs += batch * heads * rows * columns * reduction
        av_macs += batch * heads * rows * columns * v[-1]
        baseline = batch * heads * rows * math.ceil(columns / 128)
        for width, counts in modes.items():
            segments = segment_bound(reduction, width)
            counts[0] += baseline
            counts[1] += math.ceil(batch * heads * rows / segments) * math.ceil(
                columns / 128
            )
    if qk_macs + av_macs > denominator:
        raise ValueError("attention MACs exceed whole-model inventory")
    fraction = qk_macs / denominator
    return dict(
        qk_macs=qk_macs,
        av_macs=av_macs,
        qk_fraction_of_matrix_and_conv_macs=fraction,
        modes=[
            dict(
                result_scalar_bytes=width,
                baseline_qk_issue_rounds=baseline,
                ideal_packed_qk_issue_rounds=packed,
                ideal_issue_ratio=baseline / packed,
                mac_proportional_whole_model_speed_ceiling=1
                / (1 - fraction + fraction * packed / baseline),
            )
            for width, (baseline, packed) in modes.items()
        ],
    )


@contextmanager
def capture_shapes():
    calls = []
    original = F.scaled_dot_product_attention

    def capture(q, k, v, *args, **kwargs):
        calls.append(dict(q=list(q.shape), k=list(k.shape), v=list(v.shape)))
        return original(q, k, v, *args, **kwargs)

    F.scaled_dot_product_attention = capture
    try:
        yield calls
    finally:
        F.scaled_dot_product_attention = original


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-size", type=int, action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sizes = args.image_size or [256, 512, 768]
    if any(size < 16 or size % 16 for size in sizes):
        parser.error("image sizes must be positive multiples of patch size 16")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        parser.error("set HF_HUB_OFFLINE=1; this profile must not download")
    local_checkpoint(*VISION["dinov3-small"])
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "modern_model_geometry.py",
            "modern_models.py",
            "convolution_geometry.py",
            "experiment_evidence.py",
        ),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    runs = []
    for size in sizes:
        model, _, checkpoint = vision("dinov3-small", device="meta", pretrained=False)
        values = torch.empty(1, 3, size, size, dtype=torch.bfloat16, device="meta")
        with capture_shapes() as calls:
            geometry, matrices = profile_matrices(model, lambda: model(values))
        scoped = inventory(calls, geometry["matrix_and_conv_macs"])
        if scoped["qk_macs"] + scoped["av_macs"] != geometry["attention_macs"]:
            raise ValueError("independent SDPA inventories disagree")
        runs.append(
            dict(
                image_size=size,
                checkpoint=checkpoint,
                attention_shapes=calls,
                geometry=geometry,
                matrices=matrices,
                **scoped,
            )
        )
        print(size, scoped, flush=True)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            torch=torch.__version__,
            runs=runs,
            limitations=[
                "Meta configuration execution: no numerical weights or quality measured",
                "K256/N128, 256B input, 512B output are a conditional proposed contract",
                "Independent reduction taps, weight contexts, accumulators and packing required",
                "Packed streams assume ideal scheduling across heads/query rows; routing unpriced",
                "Narrowing QK output before softmax can change network quality",
                "MAC-proportional Amdahl illustration excludes nonmatrix work and all overhead",
                "Active MAC count unchanged; issue acceleration does not establish energy saving",
                "Fused FlashAttention/FSA can avoid the external intermediate-output constraint",
            ],
        ),
    )


if __name__ == "__main__":
    main()
