"""Capture pre-GRN native operands from one pinned cached CPU vision input.

Inputs/parameters and framework norm/output identities permit independent local
replay without preserving redundant full output tensors or another checkpoint.
Hooked/unhooked model outputs and one existing native receiver are checked.
"""

import argparse
import inspect
import json
import os
from pathlib import Path
import resource

import numpy as np
from PIL import Image
import timm
from timm.layers.grn import GlobalResponseNorm
import torch

from array_evidence_audit import array_identity, digest
from experiment_evidence import local_checkpoint, save_report, source_provenance
from modern_models import VISION, vision


ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--native-parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        parser.error("existing cached checkpoint and HF_HUB_OFFLINE=1 required")
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "modern_models.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    local_checkpoint(*VISION["convnextv2-tiny"])
    parent = json.loads(args.native_parent.read_text())
    if (
        parent["status"] != "complete"
        or not parent["native_repeat_matches_bytes"]
        or parent["preprocessing"]["input_size"] != [3, 224, 224]
    ):
        parser.error("complete existing native224 parent required")
    assert digest(args.image) == parent["image"]["sha256"]
    torch.set_num_threads(2)
    model, data, checkpoint = vision(
        "convnextv2-tiny", device="cpu", dtype=torch.float32
    )
    assert json.loads(json.dumps(checkpoint)) == parent["checkpoint"]
    transform = timm.data.create_transform(**data.configuration, is_training=False)
    with Image.open(args.image) as image:
        values = transform(image.convert("RGB")).unsqueeze(0)
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    records, handles = [], []
    matched = []
    prior = parent["calls"][0]
    with np.load(ROOT / prior["arrays"], allow_pickle=False) as arrays:
        assert digest(ROOT / prior["arrays"]) == prior["arrays_sha256"]
        native_receiver = array_identity(arrays["source"])

    def hook(name):
        def capture(layer, inputs, result):
            x = inputs[0]
            assert x.dtype == torch.float32 and x.ndim == 4 and layer.channel_dim == -1
            assert all(
                torch.isfinite(y).all() for y in (x, result, layer.weight, layer.bias)
            )
            g = x.norm(p=2, dim=layer.spatial_dim, keepdim=True)
            n = g / (g.mean(-1, keepdim=True) + layer.eps)
            path = output / (name + ".npz")
            np.savez_compressed(
                path,
                source=x.numpy(),
                gamma=layer.weight.numpy(),
                beta=layer.bias.numpy(),
                original_g=g.numpy(),
                original_n=n.numpy(),
            )
            record = dict(
                layer=name,
                shape=list(x.shape),
                eps=layer.eps,
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
                source_identity=array_identity(x.numpy()),
                native_output_identity=array_identity(result.numpy()),
            )
            records.append(record)
            if name.replace(".grn", ".fc2") == prior["layer"]:
                assert (
                    array_identity(result.reshape(-1, result.shape[-1]).numpy())
                    == native_receiver
                )
                matched.append(name)

        return capture

    for name, layer in model.named_modules():
        if isinstance(layer, GlobalResponseNorm):
            handles.append(layer.register_forward_hook(hook(name)))
    try:
        captured = model(values).numpy()
    finally:
        for handle in handles:
            handle.remove()
    repeated = model(values).numpy()
    assert len(records) == 18 and len(matched) == 1
    assert captured.tobytes() == repeated.tobytes()
    assert captured.tobytes() == np.array(parent["native_output"], np.float32).tobytes()
    save_report(
        output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            checkpoint=checkpoint,
            preprocessing=data.configuration,
            processed_input_identity=array_identity(values.numpy()),
            image=parent["image"],
            parent=dict(
                report=str(args.native_parent.resolve().relative_to(ROOT)),
                sha256=digest(args.native_parent),
            ),
            framework=dict(
                torch=torch.__version__,
                timm=timm.__version__,
                grn_implementation_sha256=digest(
                    Path(inspect.getsourcefile(GlobalResponseNorm))
                ),
            ),
            calls=records,
            matched_native_receiver=matched,
            native_hooked_unhooked_byte_identical=True,
            native_parent_logits_byte_identical=True,
            native_output_identity=array_identity(captured),
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "One already-used native image, not new task accuracy or population evidence",
                "Native outputs retained by identities; source/parameters/norm statistics suffice for pinned local replay",
                "No quantized model trajectory, target timing or energy measurement",
            ]
        ),
    )
    print(
        len(records),
        "native GRN inputs; parent and repeated logits byte exact",
        flush=True,
    )


if __name__ == "__main__":
    main()
