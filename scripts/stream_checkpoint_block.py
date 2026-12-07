"""Load one native module from an existing indexed checkpoint, then release it.

No checkpoint conversion, download or persistent tensor copy is performed.
The caller owns execution order and memory limits. This is experiment-side
orchestration, not a target accelerator runtime.
"""

import hashlib
import json
from pathlib import Path

from accelerate.utils import set_module_tensor_to_device
from safetensors import safe_open
import torch


class BlockLoader:
    def __init__(self, directory, *, device="cuda"):
        self.directory = Path(directory)
        self.index = json.loads(
            (self.directory / "diffusion_pytorch_model.safetensors.index.json").read_text()
        )["weight_map"]
        self.device = torch.device(device)
        self.tensor_hashes = {}
        self.loaded_bytes = 0
        self.peak_resident_parameter_bytes = 0
        self.resident_parameter_bytes = 0
        self._resident = {}

    def load(self, module, prefix="", *, skip=()):
        """Materialize parameters, checking shape/dtype and hashing native bytes."""
        identity = id(module)
        if identity in self._resident:
            raise ValueError("module is already resident")
        selected = [
            (name, value)
            for name, value in module.named_parameters()
            if name not in skip
        ]
        if any(value.device.type != "meta" for _, value in selected):
            raise ValueError("checkpoint loading requires meta parameters")
        names = []
        self._resident[identity] = (module, names, 0)
        try:
            for name, expected in selected:
                key = prefix + name
                shard = self.directory / self.index[key]
                if shard.parent != self.directory or not shard.is_file():
                    raise ValueError("checkpoint shard must be a local direct child")
                with safe_open(shard, framework="pt", device="cpu") as handle:
                    tensor = handle.get_tensor(key)
                    if tensor.shape != expected.shape or tensor.dtype != expected.dtype:
                        raise ValueError(f"checkpoint shape/dtype mismatch: {key}")
                    checksum = hashlib.sha256(
                        memoryview(tensor.contiguous().view(torch.uint8).numpy())
                    ).hexdigest()
                    if key in self.tensor_hashes and self.tensor_hashes[key] != checksum:
                        raise ValueError(f"checkpoint tensor changed: {key}")
                    self.tensor_hashes[key] = checksum
                    size = tensor.numel() * tensor.element_size()
                    set_module_tensor_to_device(module, name, self.device, value=tensor)
                    del tensor
                names.append(name)
                self.resident_parameter_bytes += size
                self.loaded_bytes += size
                self._resident[identity] = (module, names, self._resident[identity][2] + size)
                self.peak_resident_parameter_bytes = max(
                    self.peak_resident_parameter_bytes, self.resident_parameter_bytes
                )
        except BaseException:
            self.release(module)
            raise

    def release(self, module):
        record = self._resident.pop(id(module), None)
        if record is None:
            return
        _, names, size = record
        for name in names:
            set_module_tensor_to_device(module, name, "meta")
        self.resident_parameter_bytes -= size

    def close(self):
        for module, _, _ in list(self._resident.values()):
            self.release(module)
