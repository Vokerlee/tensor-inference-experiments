"""Explicit numerical receiving backends for model-side projection experiments.

Engine BF16 operands accumulate to FP32, add bias in FP32, then store BF16.
Ordered execution additionally fixes every K128 partial's FMA order. Neither
contract is inferred to match an unspecified target accelerator.
"""

from pathlib import Path
import subprocess

import torch
import torch.nn.functional as functional

from array_evidence_audit import digest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "deps/tensor-inference-engine"
BACKENDS = ("torch-bf16linear", "engine-bf16linear", "ordered-k128linear")


class ReceivingBackend:
    def __init__(self, name, library=None):
        if name not in BACKENDS:
            raise ValueError("unknown receiving arithmetic")
        self.name = name
        self.record = {"name": name}
        if name == "torch-bf16linear":
            if library is not None:
                raise ValueError(
                    "Torch receiving arithmetic does not use an engine library"
                )
            return
        if library is None or not library.is_file():
            raise ValueError("an explicit existing engine library is required")
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=ENGINE):
            raise ValueError("commit native engine sources before collecting evidence")
        self.record.update(
            library_sha256=digest(library),
            engine_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ENGINE, text=True
            ).strip(),
            engine_dirty=False,
            arithmetic="BF16 inputs; FP32 bias addition; BF16 nearest-even final store",
            binary_build_provenance="binary fingerprint and source checkout recorded; not a reproducible-build certificate",
        )
        if name == "ordered-k128linear":
            self.record.update(primitive_k=128, accumulators=1, tiled=True)
        torch.ops.load_library(str(library.resolve()))

    def __call__(self, source, weight, bias=None):
        if self.name == "torch-bf16linear":
            return functional.linear(source, weight, bias)
        if (
            source.ndim != 2
            or weight.ndim != 2
            or source.shape[1] != weight.shape[1]
            or source.dtype != torch.bfloat16
            or weight.dtype != torch.bfloat16
            or not source.is_cuda
            or source.device != weight.device
            or bias is not None
            and (bias.shape != (len(weight),) or bias.device != source.device)
        ):
            raise ValueError(
                "native receiving arithmetic needs matching CUDA BF16 matrices and optional bias"
            )
        if self.name == "engine-bf16linear":
            result = torch.ops.tensor_inference_engine.gemm(
                source.contiguous(), weight.T, True
            )
        else:
            result, invalid = torch.ops.tensor_inference_engine.ordered_gemm(
                source.contiguous(),
                weight.T.contiguous(),
                128,
                1,
                None,
                None,
                True,
                True,
            )
            if invalid.item():
                raise ValueError(
                    "ordered receiving arithmetic reported an invalid output"
                )
        if bias is not None:
            result = result + bias.float()
        return result.to(torch.bfloat16)
