"""Explicit shared INT8 code storage with independent logical scale arrays.

Candidate aliases are verified once against actual code bytes. Rejected planes
remain separate. Logical views never expose a hidden materialized `.codes`;
group readers return their real temporary-gather cost explicitly.
"""

from dataclasses import dataclass

import torch

from block_scale_formats import Weights


def retained_bytes(*tensors):
    """Count actual unique allocations, including any retained storage padding."""
    storages = {
        (
            tensor.device,
            tensor.untyped_storage().data_ptr(),
        ): tensor.untyped_storage().nbytes()
        for tensor in tensors
    }
    return sum(storages.values())


@dataclass(frozen=True)
class CodePanel:
    codes: torch.Tensor
    gathered_code_values: int


@dataclass(frozen=True)
class CodeBank:
    codes: torch.Tensor
    panel_nonzero: torch.Tensor
    block: int

    @property
    def storage_bytes(self):
        return self.codes.untyped_storage().nbytes()

    def read_group(self, group, indices=None):
        if not 0 <= group < self.codes.shape[1] // self.block:
            raise ValueError("code-bank group outside prepared range")
        panel = self.codes[:, group * self.block : (group + 1) * self.block]
        if indices is None:
            return CodePanel(panel, 0)
        if (
            indices.dtype != torch.int64
            or indices.device != self.codes.device
            or indices.ndim != 1
        ):
            raise ValueError(
                "one-dimensional INT64 plane indices on bank device required"
            )
        selected = panel.index_select(0, indices)
        return CodePanel(selected, selected.numel())


@dataclass(frozen=True)
class WeightView:
    bank: CodeBank
    plane_ids: tuple[int, ...]
    indices: torch.Tensor
    scales: torch.Tensor
    channels: int
    format: str

    @property
    def block(self):
        return self.bank.block

    @property
    def code_shape(self):
        return (len(self.plane_ids), *self.bank.codes.shape[1:])

    @property
    def device(self):
        return self.bank.codes.device

    @property
    def logical_code_bytes(self):
        return len(self.plane_ids) * self.bank.codes.shape[1] * self.bank.codes.shape[2]

    def read_group(self, group):
        if self.plane_ids == tuple(range(len(self.plane_ids))):
            return CodePanel(
                self.bank.read_group(group).codes[: len(self.plane_ids)], 0
            )
        return self.bank.read_group(group, self.indices)


@dataclass(frozen=True)
class SharedWeights:
    first: WeightView
    second: WeightView
    accepted_aliases: tuple[bool, ...]
    independent_code_bytes: int
    preparation_new_code_copy_bytes: int

    @property
    def bank(self):
        return self.first.bank

    @property
    def metadata_bytes(self):
        """Device maps, actual boolean panel flags and separate scale arrays."""
        return retained_bytes(
            self.first.indices,
            self.second.indices,
            self.bank.panel_nonzero,
            self.first.scales,
            self.second.scales,
        )

    @property
    def preparation_peak_code_bytes(self):
        return self.independent_code_bytes + self.preparation_new_code_copy_bytes


def _validate(weights):
    if (
        not isinstance(weights, Weights)
        or weights.codes.ndim != 3
        or min(weights.codes.shape) < 1
        or weights.codes.dtype != torch.int8
        or weights.block not in (128, 256)
        or weights.codes.shape[1] % weights.block
        or not 1 <= weights.channels <= weights.codes.shape[1]
        or weights.scales.shape
        != (
            weights.codes.shape[0],
            weights.codes.shape[1] // weights.block,
            weights.codes.shape[-1],
        )
        or weights.scales.dtype != torch.float32
        or weights.scales.device != weights.codes.device
        or not torch.isfinite(weights.scales).all()
        or (weights.scales <= 0).any()
        or (weights.codes == -128).any()
    ):
        raise ValueError("finite positive-scale prepared INT8 weights required")


def share(first, second, candidate_planes):
    """Create a real bank and two views, preserving every original logical scale.

    candidate_planes[i] is a second-operand plane to compare with first plane i,
    or -1 for no proposed alias. A mismatching candidate is appended as a full
    independent plane; weights are never changed to force a match. Host tuples
    hold the same mapping as actual device INT64 tensors, not a packed format.
    """
    _validate(first)
    _validate(second)
    candidates = tuple(candidate_planes)
    if (
        first.block != second.block
        or first.channels != second.channels
        or first.codes.shape[1:] != second.codes.shape[1:]
        or first.codes.device != second.codes.device
        or len(candidates) != first.codes.shape[0]
        or any(
            type(i) is not int or i < -1 or i >= second.codes.shape[0]
            for i in candidates
        )
    ):
        raise ValueError(
            "matching code geometry and valid candidate plane map required"
        )
    accepted = []
    fallback = []
    plane_ids = []
    for plane, candidate in enumerate(candidates):
        equal = candidate >= 0 and torch.equal(
            first.codes[plane], second.codes[candidate]
        )
        accepted.append(equal)
        if equal:
            plane_ids.append(candidate)
        else:
            plane_ids.append(second.codes.shape[0] + len(fallback))
            fallback.append(plane)
    if fallback:
        indices = torch.tensor(fallback, device=first.codes.device, dtype=torch.int64)
        extras = first.codes.index_select(0, indices)
        codes = torch.cat((second.codes, extras), dim=0)
        copied = codes.numel() + extras.numel()
    else:
        codes = second.codes
        copied = 0
    shaped = codes.reshape(codes.shape[0], -1, first.block, codes.shape[-1])
    flags = torch.stack(
        [panel.ne(0).any(dim=(2, 3)) for panel in shaped.split(128, dim=-1)], dim=-1
    )
    bank = CodeBank(codes, flags, first.block)

    def view(weights, mapping):
        return WeightView(
            bank,
            tuple(mapping),
            torch.tensor(mapping, device=codes.device, dtype=torch.int64),
            weights.scales,
            weights.channels,
            weights.format,
        )

    return SharedWeights(
        view(first, plane_ids),
        view(second, range(second.codes.shape[0])),
        tuple(accepted),
        retained_bytes(first.codes, second.codes),
        copied,
    )
