"""Load local SANA text and denoising components sequentially, without a VAE.

Prompt embeddings stay in memory. Model shards stream directly to the GPU;
there is no CPU model replica, disk offload, download, or tensor cache export.
The caller must impose host memory limits and set a GPU allocator fraction.
"""

import gc
import inspect
import json
from pathlib import Path

import torch

from array_evidence_audit import array_identity, digest


@torch.inference_mode()
def load_pipeline(checkpoint, settings):
    from diffusers import SanaSprintPipeline, SanaTransformer2DModel, SCMScheduler
    from transformers import Gemma2Model, GemmaTokenizerFast

    checkpoint = Path(checkpoint)
    weight_bytes = json.loads(
        (checkpoint / "text_encoder/model.safetensors.index.json").read_text()
    )["metadata"]["total_size"]
    free, total = torch.cuda.mem_get_info()
    allocator_available = int(total * 0.5) - torch.cuda.memory_allocated()
    if min(free, allocator_available) < weight_bytes + 512 * 1024**2:
        raise RuntimeError("insufficient GPU headroom for the local text encoder")
    tokenizer = GemmaTokenizerFast.from_pretrained(
        checkpoint / "tokenizer", local_files_only=True
    )
    encoder = (
        Gemma2Model.from_pretrained(
            checkpoint / "text_encoder",
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        .eval()
        .requires_grad_(False)
    )
    text_pipe = SanaSprintPipeline(tokenizer, encoder, None, None, None)
    parameters = inspect.signature(SanaSprintPipeline.__call__).parameters
    # encode_prompt's default omits the instruction used by __call__. Retain
    # the installed pipeline's original prompt semantics explicitly.
    prompt, mask = text_pipe.encode_prompt(
        settings["prompt"],
        device=torch.device("cuda"),
        clean_caption=parameters["clean_caption"].default,
        max_sequence_length=parameters["max_sequence_length"].default,
        complex_human_instruction=parameters["complex_human_instruction"].default,
    )
    metadata = dict(
        text_checkpoint_bytes=weight_bytes,
        prompt_identity=array_identity(prompt.float().cpu().numpy()),
        prompt_mask_identity=array_identity(mask.cpu().numpy()),
        text_gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        text_attention_implementation=encoder.config._attn_implementation,
        installed_pipeline_sha256=digest(Path(inspect.getfile(SanaSprintPipeline))),
        installed_text_encoder_sha256=digest(Path(inspect.getfile(Gemma2Model))),
        persistent_prompt_cache_written=False,
    )
    del text_pipe, encoder, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    metadata["gpu_allocated_after_text_release"] = torch.cuda.memory_allocated()
    if torch.cuda.memory_allocated() > 32 * 1024**2:
        raise RuntimeError("text model remained resident after component release")
    transformer = (
        SanaTransformer2DModel.from_pretrained(
            checkpoint / "transformer",
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        .eval()
        .requires_grad_(False)
    )
    scheduler = SCMScheduler.from_pretrained(
        checkpoint / "scheduler", local_files_only=True
    )
    pipe = SanaSprintPipeline(None, None, None, transformer, scheduler)
    pipe.set_progress_bar_config(disable=True)
    metadata["installed_transformer_sha256"] = digest(
        Path(inspect.getfile(SanaTransformer2DModel))
    )
    return pipe, prompt, mask, metadata


@torch.inference_mode()
def generate(pipe, prompt, mask, settings, callback=None):
    options = {}
    if "intermediate_timesteps" in settings:
        options["intermediate_timesteps"] = settings["intermediate_timesteps"]
    return pipe(
        prompt_embeds=prompt,
        prompt_attention_mask=mask,
        num_inference_steps=settings["steps"],
        height=settings["height"],
        width=settings["width"],
        guidance_scale=settings["guidance_scale"],
        output_type="latent",
        generator=torch.Generator("cuda").manual_seed(settings["seed"]),
        callback_on_step_end=callback,
        **options,
    ).images
