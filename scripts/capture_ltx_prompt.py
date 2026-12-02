#!/usr/bin/env python3
"""Prepare real native LTX positive/negative prompt tensors from local weights.

Uses the installed pipeline's own text-encoding method. CPU offload is a research
execution aid, not target-chip performance. No network download or model change.
"""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from accelerate import cpu_offload
from diffusers import LTXPipeline, FlowMatchEulerDiscreteScheduler
from transformers import T5EncoderModel, T5TokenizerFast
from array_evidence_audit import digest, array_identity
from convolution_regions import same_bits
from ltx_decoder_capture import REPOSITORY, REVISION
from experiment_evidence import (
    checkpoint_hashes,
    local_checkpoint,
    save_report,
    source_provenance,
)

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def capture(args):
    provenance = source_provenance(
        ROOT,
        (
            "capture_ltx_prompt.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
            "convolution_regions.py",
            "ltx_decoder_capture.py",
            "video_input.py",
        ),
    )
    checkpoint = local_checkpoint(REPOSITORY, REVISION, args.checkpoint)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    prompt = args.prompt
    report = {
        "status": "running",
        "scope": __doc__,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": digest(Path(__file__)),
        **provenance,
        "repository": REPOSITORY,
        "revision": REVISION,
        "settings": {
            "positive_prompt": prompt,
            "negative_prompt": args.negative_prompt,
            "max_sequence_length": args.max_sequence_length,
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
        save_report(target, report)

    save()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    try:
        report["checkpoint_files_sha256"] = checkpoint_hashes(
            checkpoint, ("text_encoder", "tokenizer", "scheduler")
        )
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
        texts = [prompt, args.negative_prompt]

        def execute():
            return pipe._get_t5_prompt_embeds(
                texts,
                num_videos_per_prompt=1,
                max_sequence_length=args.max_sequence_length,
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
            max_length=args.max_sequence_length,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--max-sequence-length", type=int, default=128)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.max_sequence_length <= 256:
        parser.error("a positive sequence length not exceeding256 is required")
    capture(args)


if __name__ == "__main__":
    main()
