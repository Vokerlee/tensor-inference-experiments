"""Weight-only low-rank estimates of paired activation/weight errors.

For one product plane, error is delta @ Wq + X @ D, with D=Wq-W.
Preparation projects receiving weights onto one or two mean-output directions.
The remaining per-channel2x2 quadratic is stored as a triangular factor,
so quantized metadata still describes a sum of squares. This standard
low-rank/block-diagonal surrogate is not a full-output error certificate.
Runtime uses linear reductions and elementwise energies, no receiving GEMM.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Geometry:
    delta_factor: torch.Tensor
    source_factor: torch.Tensor
    residual_factor: torch.Tensor
    basis: torch.Tensor

    @property
    def rank(self) -> int:
        return self.delta_factor.shape[-1]

    @property
    def runtime_metadata_bytes(self) -> int:
        return sum(
            value.numel() * value.element_size()
            for value in (self.delta_factor, self.source_factor, self.residual_factor)
        )

    def to(self, *, device=None, dtype=None) -> "Geometry":
        return Geometry(
            *(
                value.to(device=device, dtype=dtype)
                for value in (
                    self.delta_factor,
                    self.source_factor,
                    self.residual_factor,
                    self.basis,
                )
            )
        )


@dataclass(frozen=True)
class Prediction:
    energy: torch.Tensor
    projected: torch.Tensor
    residual_energy: torch.Tensor
    work: dict


def prepare(
    weight: torch.Tensor,
    difference: torch.Tensor,
    rank: int = 1,
    *,
    dtype=torch.float32
) -> Geometry:
    """Prepare immutable coefficients without activation statistics/calibration.

    weight/difference:[planes,C,N]. Basis construction is FP64, and metadata
    stores the requested dtype. Basis vectors are provenance/preparation only;
    delta/source factors and three residual coefficients form runtime state.
    """
    if (
        weight.ndim != 3
        or weight.shape != difference.shape
        or min(weight.shape) < 1
        or rank not in (0, 1, 2)
        or isinstance(rank, bool)
        or dtype not in (torch.float32, torch.float64)
        or weight.device != difference.device
        or not torch.isfinite(weight).all()
        or not torch.isfinite(difference).all()
    ):
        raise ValueError("finite matching[planes,C,N] weights and rank0/1/2 required")
    weight, difference = weight.detach().double(), difference.detach().double()
    planes, channels, outputs = weight.shape
    basis = torch.zeros(
        planes, outputs, rank, dtype=torch.float64, device=weight.device
    )
    for plane in range(planes):
        chosen = []
        for candidate in (weight[plane].sum(0), difference[plane].sum(0))[:rank]:
            original_norm = torch.linalg.vector_norm(candidate)
            remainder = candidate.clone()
            for previous in chosen:
                remainder -= torch.dot(previous, remainder) * previous
            norm = torch.linalg.vector_norm(remainder)
            threshold = (
                64
                * torch.finfo(torch.float64).eps
                * max(channels, outputs)
                * original_norm
            )
            if norm > threshold and norm > 0:
                chosen.append(remainder / norm)
        for column, value in enumerate(chosen):
            basis[plane, :, column] = value
    # Preparation only. No such matrix product occurs in predict().
    delta_factor = weight @ basis
    source_factor = difference @ basis
    a = (weight.square().sum(-1) - delta_factor.square().sum(-1)).clamp_min(0)
    b = (difference.square().sum(-1) - source_factor.square().sum(-1)).clamp_min(0)
    cross = (weight * difference).sum(-1) - (delta_factor * source_factor).sum(-1)
    # The exact projected residual is PSD. Remove FP64 roundoff before its
    # square-root factorization; a zero diagonal also requires zero cross.
    bound = torch.sqrt(a * b)
    cross = cross.clamp(min=-bound, max=bound)
    first = torch.sqrt(a)
    safe = torch.where(first > 0, first, torch.ones_like(first))
    mixed = torch.where(first > 0, cross / safe, torch.zeros_like(cross))
    second = torch.sqrt((b - mixed.square()).clamp_min(0))
    residual = torch.stack((first, mixed, second), -1)
    geometry = Geometry(delta_factor, source_factor, residual, basis).to(dtype=dtype)
    if any(
        not torch.isfinite(value).all()
        for value in (
            geometry.delta_factor,
            geometry.source_factor,
            geometry.residual_factor,
        )
    ):
        raise ValueError("prepared factors overflow requested metadata dtype")
    return geometry


def predict(
    source: torch.Tensor, delta: torch.Tensor, geometry: Geometry
) -> Prediction:
    """Return per-plane/row energy plus explicit unfused scalar-work counts.

    Metadata and arithmetic use geometry's dtype. Work counts reflect this
    reference expression, not chip cycles, physical traffic or fused kernels.
    """
    if (
        source.ndim != 3
        or source.shape != delta.shape
        or source.shape[0] != geometry.delta_factor.shape[0]
        or source.shape[-1] != geometry.delta_factor.shape[1]
        or source.device != delta.device
        or source.device != geometry.delta_factor.device
        or min(source.shape) < 1
    ):
        raise ValueError("matching[planes,rows,C] source/errors and geometry required")
    dtype = geometry.delta_factor.dtype
    source, delta = source.to(dtype), delta.to(dtype)
    first, mixed, second = (
        geometry.residual_factor[:, :, i][:, None] for i in range(3)
    )
    first_component = delta * first + source * mixed
    second_component = source * second
    residual = (first_component.square() + second_component.square()).sum(-1)
    projected = []
    for rank in range(geometry.rank):
        state = (
            delta * geometry.delta_factor[:, None, :, rank]
            + source * geometry.source_factor[:, None, :, rank]
        ).sum(-1)
        projected.append(state)
    states = (
        torch.stack(projected, -1)
        if projected
        else source.new_empty(*source.shape[:2], 0)
    )
    energy = residual + states.square().sum(-1) if projected else residual
    planes, rows, channels = source.shape
    cells = planes * rows * channels
    work = {
        "scalar_multiplications": (5 + 2 * geometry.rank) * cells
        + geometry.rank * planes * rows,
        "scalar_additions": (3 + 2 * geometry.rank) * cells - planes * rows,
        "runtime_metadata_unique_bytes": geometry.runtime_metadata_bytes,
        "runtime_metadata_logical_coefficient_uses": (3 + 2 * geometry.rank) * cells,
        "projected_state_values": planes * rows * geometry.rank,
        "prepared_basis_runtime_uses": 0,
        "scope": "Unfused scalar expression counts and unique factor storage; no hardware traffic or timing claim",
    }
    return Prediction(energy, states, residual, work)
