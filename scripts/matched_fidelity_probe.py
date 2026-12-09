"""Capture high/low outputs on identical copied inputs, returning the high path."""

from dataclasses import dataclass, field
from copy import deepcopy
import json

import numpy as np
import torch

from array_evidence_audit import array_identity


def host(value):
    value = value.detach()
    if value.dtype == torch.bfloat16:
        value = value.float()
    return value.cpu().numpy().copy()


def output_tensor(result):
    if isinstance(result, torch.Tensor):
        return result
    if isinstance(result, (tuple, list)) and isinstance(result[0], torch.Tensor):
        return result[0]
    if isinstance(getattr(result, "sample", None), torch.Tensor):
        return result.sample
    raise ValueError("a tensor, tensor-first tuple or sample output is required")


def clone_argument(value):
    return value.clone(memory_format=torch.preserve_format) if isinstance(value, torch.Tensor) else deepcopy(value)


@dataclass
class MatchedFidelityProbe:
    forward: object
    mode: object
    bits: tuple[int, ...] = (8, 4)
    shared: dict = field(default_factory=dict)
    arrays: dict = field(default_factory=dict)
    records: list = field(default_factory=list)

    @torch.inference_mode()
    def __call__(self, *args, **kwargs):
        prefix = f"step{len(self.records):02d}"
        record = dict(step=len(self.records), arguments={}, outputs={})
        for name, value in [(f"arg{i}", value) for i, value in enumerate(args)] + list(kwargs.items()):
            if not isinstance(value, torch.Tensor):
                json.dumps(value, allow_nan=False)
                record["arguments"][name] = dict(literal=deepcopy(value))
                continue
            data = host(value)
            identity = array_identity(data)
            key = f"{prefix}-input-{name}"
            if name in ("encoder_hidden_states", "encoder_attention_mask"):
                key = name
                if key in self.shared:
                    if array_identity(self.shared[key]) != identity:
                        raise ValueError("declared shared conditioning changed")
                else:
                    self.shared[key] = data
                container = "conditioning.npz"
            else:
                self.arrays[key] = data
                container = "trace"
            record["arguments"][name] = dict(array=key, container=container,
                                             source_dtype=str(value.dtype), identity=identity)
            if name == "timestep":
                if data.size != 1 and not np.equal(data, data.flat[0]).all():
                    raise ValueError("the probe requires a common timestep per call")
                record["model_timestep"] = float(data.flat[0])
        cuda = any(isinstance(v, torch.Tensor) and v.is_cuda for v in (*args, *kwargs.values()))
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if cuda else None
        high_result = None
        try:
            for bits in (None, *self.bits):
                label = "high" if bits is None else f"a{bits}"
                self.mode.bits, self.mode.label = bits, f"{prefix}-{label}"
                copied_args = tuple(map(clone_argument, args))
                copied_kwargs = {name: clone_argument(value) for name, value in kwargs.items()}
                try:
                    result = self.forward(*copied_args, **copied_kwargs)
                    tensor = output_tensor(result)
                    data = host(tensor)
                    if bits is None:
                        high_result = result
                    key = f"{prefix}-{label}"
                    self.arrays[key] = data
                    record["outputs"][label] = dict(status="complete", array=key,
                                                    source_dtype=str(tensor.dtype),
                                                    finite=bool(np.isfinite(data).all()),
                                                    identity=array_identity(data))
                except ValueError as error:
                    if bits is None:
                        raise
                    record["outputs"][label] = dict(status="unsupported", error=str(error))
                if not torch.equal(cpu_rng, torch.get_rng_state()) or (
                    cuda and not torch.equal(cuda_rng, torch.cuda.get_rng_state())
                ):
                    raise ValueError("a diagnostic evaluation consumed RNG state")
        finally:
            self.mode.bits = None
        self.records.append(record)
        return high_result
