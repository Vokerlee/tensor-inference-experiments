"""Prepare real native LTX positive/negative prompt tensors from local weights.

Uses the installed pipeline's own text-encoding method. CPU offload is a research
execution aid, not target-chip performance. No network download or model change.
"""

from datetime import datetime, timezone
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).parent
EXPERIMENTS = ROOT.parents[1] / "code/tensor-inference-experiments"
sys.path.insert(0, str(EXPERIMENTS / "scripts"))

import numpy as np
import torch
from accelerate import cpu_offload
from diffusers import LTXPipeline, FlowMatchEulerDiscreteScheduler
from transformers import T5EncoderModel, T5TokenizerFast
from array_evidence_audit import digest, array_identity
from convolution_regions import same_bits
from ltx_decoder_capture import REPOSITORY, REVISION


@torch.inference_mode()
def main():
    out = ROOT / "ltx-cached-native-prompt-20261202"
    out.mkdir(exist_ok=False)
    checkpoint = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + REPOSITORY.replace("/", "--"))
        / "snapshots"
        / REVISION
    )
    assert checkpoint.is_dir()
    prompt = (
        "A red ceramic teapot on a wooden table, soft daylight, detailed photograph."
    )
    report = {
        "status": "running",
        "scope": __doc__,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": digest(Path(__file__)),
        "repository": REPOSITORY,
        "revision": REVISION,
        "settings": {
            "positive_prompt": prompt,
            "negative_prompt": "",
            "max_sequence_length": 128,
            "dtype": "torch.bfloat16",
        },
        "software": {
            name: version(name)
            for name in (
                "torch",
                "transformers",
                "diffusers",
                "accelerate",
                "safetensors",
            )
        },
        "checkpoint_files_sha256": {},
    }
    target = out / "report.json"

    def save():
        target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        for folder in ("text_encoder", "tokenizer", "scheduler"):
            for path in sorted((checkpoint / folder).iterdir()):
                if path.is_file():
                    report["checkpoint_files_sha256"][
                        str(path.relative_to(checkpoint))
                    ] = digest(path)
        save()
        tokenizer = T5TokenizerFast.from_pretrained(
            checkpoint / "tokenizer", local_files_only=True
        )
        encoder = (
            T5EncoderModel.from_pretrained(
                checkpoint / "text_encoder",
                torch_dtype=torch.bfloat16,
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
            .eval()
            .requires_grad_(False)
        )
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            checkpoint / "scheduler", local_files_only=True
        )
        pipe = LTXPipeline(
            scheduler=scheduler,
            vae=None,
            text_encoder=encoder,
            tokenizer=tokenizer,
            transformer=None,
        )
        cpu_offload(encoder, execution_device=torch.device("cuda"))
        for label, model in [("pipeline", pipe), ("text_encoder", encoder)]:
            path = Path(inspect.getfile(type(model)))
            shutil.copyfile(path, out / f"installed_{label}.py")
            report[f"installed_{label}_sha256"] = digest(path)
        texts = [prompt, ""]

        def execute():
            return pipe._get_t5_prompt_embeds(
                texts,
                num_videos_per_prompt=1,
                max_sequence_length=128,
                device=torch.device("cuda"),
                dtype=torch.bfloat16,
            )

        embeddings, mask = execute()
        embeddings = embeddings.float().cpu()
        mask = mask.cpu()
        if not torch.isfinite(embeddings).all():
            raise ValueError("native prompt embeddings are not finite")
        repeated, repeat_mask = execute()
        report["native_repeat_matches_bytes"] = same_bits(
            embeddings, repeated.float().cpu()
        ) and same_bits(mask, repeat_mask.cpu())
        if not report["native_repeat_matches_bytes"]:
            raise ValueError("native text encoding was not byte-repeatable")
        tokenized = tokenizer(
            texts,
            padding="max_length",
            max_length=128,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        arrays = {
            "prompt_embeds": embeddings.numpy()[:1],
            "negative_prompt_embeds": embeddings.numpy()[1:],
            "prompt_attention_mask": mask.numpy()[:1],
            "negative_prompt_attention_mask": mask.numpy()[1:],
            "token_ids": tokenized.input_ids.numpy(),
        }
        np.savez_compressed(out / "prompt.npz", **arrays)
        report["arrays"] = "prompt.npz"
        report["arrays_sha256"] = digest(out / "prompt.npz")
        report["array_identities"] = {
            name: array_identity(value) for name, value in arrays.items()
        }
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        report["status"] = "complete"
        save()
        print(
            "COMPLETE",
            embeddings.shape,
            report["native_repeat_matches_bytes"],
            flush=True,
        )
    except Exception as error:
        report.update(
            status="failed",
            failure={"type": type(error).__name__, "message": str(error)},
        )
        save()
        raise


if __name__ == "__main__":
    main()
