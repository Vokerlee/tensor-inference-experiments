"""Count reference prepared-tensor storage without treating views as copies.

These are software-owned storage capacities, not accelerator SRAM residency,
transfer traffic, native graph-wide peak memory or a hardware energy model.
"""

from dataclasses import fields, is_dataclass

import torch


def describe(value):
    seen = {}
    logical = count = 0

    def visit(current):
        nonlocal logical, count
        if isinstance(current, torch.Tensor):
            if current.layout != torch.strided or current.device.type == "meta":
                raise ValueError("materialized dense prepared tensors required")
            storage = current.untyped_storage()
            seen[(str(current.device), storage._cdata)] = storage.nbytes()
            logical += current.numel() * current.element_size()
            count += 1
        elif is_dataclass(current) and not isinstance(current, type):
            for field in fields(current):
                visit(getattr(current, field.name))
        elif isinstance(current, dict):
            for child in current.values():
                visit(child)
        elif isinstance(current, (list, tuple)):
            for child in current:
                visit(child)

    visit(value)
    return {
        "tensor_fields": count,
        "unique_storages": len(seen),
        "owned_storage_bytes": sum(seen.values()),
        "logical_view_bytes": logical,
        "scope": "reference prepared tensors only; excludes model originals, activations, workspaces and outputs",
    }
