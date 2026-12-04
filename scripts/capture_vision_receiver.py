"""Capture every row of one native ConvNeXtV2 receiver using cached CPU inputs.

No quantized policy is installed. A repeated unhooked forward checks native
descriptor/logit bytes. The configured resolution is not an accuracy benchmark.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image
import timm
import torch

from array_evidence_audit import digest
from experiment_evidence import local_checkpoint, save_report, source_provenance
from modern_models import VISION, vision


ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=768)
    parser.add_argument("--layer", default="stages.1.blocks.0.mlp.fc2")
    parser.add_argument("--columns", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.image_size < 32 or args.image_size % 32 or args.columns < 1:
        parser.error("positive resolution divisible by32 and positive columns required")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        parser.error("HF_HUB_OFFLINE=1 and existing cached weights required")
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    local_checkpoint(*VISION["convnextv2-tiny"])
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "modern_models.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    torch.set_num_threads(2)
    model, data, checkpoint = vision(
        "convnextv2-tiny", device="cpu", dtype=torch.float32
    )
    module = model.get_submodule(args.layer)
    if not isinstance(module, torch.nn.Linear) or args.columns > module.out_features:
        raise ValueError("a Linear receiver with enough output columns required")
    configuration = dict(
        data.configuration, input_size=(3, args.image_size, args.image_size)
    )
    transform = timm.data.create_transform(**configuration, is_training=False)
    with Image.open(args.image) as image:
        values = transform(image.convert("RGB")).unsqueeze(0)
    args.output.mkdir(parents=True, exist_ok=False)
    records = []

    def capture(layer, inputs, output):
        if records:
            raise ValueError(
                "this initial capture requires exactly one receiver invocation"
            )
        source = inputs[0]
        if (
            source.shape[-1] != layer.in_features
            or output.shape[:-1] != source.shape[:-1]
        ):
            raise ValueError("channels-last linear receiver required")
        arrays = dict(
            source=np.ascontiguousarray(source.reshape(-1, layer.in_features).numpy()),
            weight_kn=np.ascontiguousarray(layer.weight[: args.columns].numpy().T),
            bias=(
                np.ascontiguousarray(layer.bias[: args.columns].numpy())
                if layer.bias is not None
                else np.zeros(args.columns, np.float32)
            ),
            native_output=np.ascontiguousarray(
                output[..., : args.columns].reshape(-1, args.columns).numpy()
            ),
        )
        if not all(np.isfinite(array).all() for array in arrays.values()):
            raise ValueError("finite native capture required")
        path = args.output / "receiver.npz"
        np.savez_compressed(path, **arrays)
        records.append(
            dict(
                layer=args.layer,
                source_shape=list(source.shape),
                full_output_shape=list(output.shape),
                matrix_shape=[
                    arrays["source"].shape[0],
                    layer.in_features,
                    args.columns,
                ],
                arrays=str(path.relative_to(ROOT)),
                arrays_sha256=digest(path),
            )
        )

    handle = module.register_forward_hook(capture)
    try:
        native = model(values).numpy()
    finally:
        handle.remove()
    repeated = model(values).numpy()
    if len(records) != 1 or native.tobytes() != repeated.tobytes():
        raise ValueError("capture changed native output bytes or missed the receiver")
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            torch=torch.__version__,
            checkpoint=checkpoint,
            preprocessing=configuration,
            image=dict(name=args.image.name, sha256=digest(args.image)),
            calls=records,
            native_repeat_matches_bytes=True,
            native_output=native.tolist(),
            limitations=[
                "One existing image, native FP32 trajectory at a configured resolution",
                "All receiver rows but only the selected first output columns are retained",
                "No quantized trajectory, population accuracy, target timing or energy measured",
            ],
        ),
    )
    print(records[0]["matrix_shape"], "native repeat byte exact", flush=True)


if __name__ == "__main__":
    main()
