"""Execute affine9 HIGH with zero/sparse/complement routes and dense fallback.

Known bit-plane algebra, implemented as an experiment-side CPU/CUDA receiver.
Required integer products return FP32 before merging; no policy GEMM is used.
All logical weight reads/vector additions are reported separately from CUDA
row padding and calls. These counts do not establish target latency or energy.
"""

from dataclasses import dataclass
from math import ceil, log2

import numpy as np
import torch

from cuda_affine_group import DeviceSource


@dataclass(frozen=True)
class HighPlan:
    source: DeviceSource
    valid_k: int
    limit: int
    dense: tuple[int, ...]
    sparse: tuple[tuple[int, tuple[int, ...]], ...]
    complement: tuple[int, ...]
    zero: int
    raw_degrees: tuple[int, ...]
    active_degrees: tuple[int, ...]
    fused_centers: torch.Tensor | None = None
    sparse_coefficients: tuple[tuple[int, ...], ...] | None = None
    integer_restore_centers: torch.Tensor | None = None
    gate_integer_centers: bool = False


def plan(source, *, valid_k=256, limit=4, complement=True, fuse_integer_center=False):
    if type(valid_k) is not int or not 1 <= valid_k <= 256 or limit not in (0, 1, 2, 4):
        raise ValueError("valid K prefix1..256 and sparse limit0/1/2/4 required")
    if source.high is None:
        raise ValueError("affine9 source with a required binary HIGH plane expected")
    if type(fuse_integer_center) is not bool:
        raise ValueError("integer center fusion requires an explicit Boolean mode")
    high = source.high.detach().cpu().numpy()
    if (
        high.shape != tuple(source.low.shape)
        or high.shape[1] != 256
        or np.any((high != 0) & (high != 1))
    ):
        raise ValueError("matching binary HIGH and K256 LOW required")
    raw_degrees = high.sum(-1, dtype=np.int32)
    active = high[:, :valid_k]
    degrees = active.sum(-1, dtype=np.int32)
    dense, sparse, complements = [], [], []
    zero = 0
    for row, degree in enumerate(degrees):
        use_complement = complement and degree > limit and valid_k - degree <= limit
        if use_complement:
            complements.append(row)
        indices = tuple(
            int(i) for i in np.flatnonzero(active[row] == (0 if use_complement else 1))
        )
        if len(indices) <= limit:
            if indices:
                sparse.append((row, indices))
            elif not use_complement:
                zero += 1
        else:
            dense.append(row)
    fused_centers = None
    if fuse_integer_center and complements:
        centers = source.centers
        if (
            centers.dtype != torch.float32
            or centers.shape != (len(high),)
            or not torch.isfinite(centers).all()
            or torch.any(centers != centers.round())
            or torch.any(centers < -383)
            or torch.any(centers > 128)
        ):
            raise ValueError(
                "affine9 integer centers in [-383,128] required for fusion"
            )
        # Source-only adjustment once per K/M context, reused across N panels.
        # The reference retains this separate F32 vector; a packed in-place
        # center header is a distinct implementation, not assumed free here.
        fused_centers = centers.clone()
        fused_centers[complements] += 256
    return HighPlan(
        source,
        valid_k,
        limit,
        tuple(dense),
        tuple(sparse),
        tuple(complements),
        zero,
        tuple(int(x) for x in raw_degrees),
        tuple(int(x) for x in degrees),
        fused_centers,
    )


def _padded_dot(values, bank):
    rows = len(values)
    host_rows = max(32, ceil(rows / 16) * 16) if values.device.type == "cuda" else rows
    if host_rows != rows:
        padded = torch.zeros((host_rows, 256), device=values.device, dtype=torch.int8)
        padded[:rows] = values
        values = padded
    return torch._int_mm(values, bank).float()[:rows], host_rows


@torch.inference_mode()
def product(source, weights, weight_steps, routing, *, offset=None):
    if (
        routing.source is not source
        or weights.dtype != np.int8
        or weights.shape != (256, 128)
        or weight_steps.dtype != np.float32
        or weight_steps.shape != (128,)
        or not np.isfinite(weight_steps).all()
        or np.any(weight_steps <= 0)
        or np.any(weights[routing.valid_k :] != 0)
    ):
        raise ValueError(
            "matching source plan, zero-padded W8 K256/N128 bank and positive scales required"
        )
    rows = len(source.low)
    if routing.sparse_coefficients is not None:
        if (
            len(routing.sparse_coefficients) != len(routing.sparse)
            or routing.complement
            or any(
                len(signs) != len(indices) or any(sign not in (-1, 1) for sign in signs)
                for (_, indices), signs in zip(
                    routing.sparse, routing.sparse_coefficients, strict=True
                )
            )
        ):
            raise ValueError(
                "one matching signed coefficient per sparse index required"
            )
    if routing.integer_restore_centers is not None:
        centers = routing.integer_restore_centers
        if (
            offset is None
            or centers.dtype != torch.float32
            or centers.shape != (rows,)
            or centers.device != source.low.device
            or not torch.isfinite(centers).all()
            or torch.any(centers != centers.round())
            or torch.any((centers < 0) | (centers > 256))
        ):
            raise ValueError(
                "FP32 integer restoration0..256 before floating offset required"
            )
    if offset is not None and (
        offset.dtype != np.float32
        or offset.size != rows
        or not np.isfinite(offset).all()
    ):
        raise ValueError("one finite FP32 floating offset per source row required")
    if offset is not None and routing.fused_centers is not None:
        raise ValueError(
            "integer center fusion cannot replace a floating-offset epilogue"
        )
    device = source.low.device
    bank = torch.from_numpy(np.ascontiguousarray(weights.T)).to(device).T
    merged, host_low_rows = _padded_dot(source.low, bank)
    high = torch.zeros_like(merged)
    host_high_rows = 0
    if routing.dense:
        selected = torch.tensor(routing.dense, device=device, dtype=torch.long)
        values, host_high_rows = _padded_dot(
            source.high.index_select(0, selected), bank
        )
        high.index_copy_(0, selected, values)
    complement_set = set(routing.complement)
    # Batch equal-degree gathers. Integer reduction is exact in either order;
    # Python does not launch a separate gather/reduction for every source row.
    sparse_batches = 0
    coefficients = (
        {
            row: signs
            for (row, _), signs in zip(
                routing.sparse, routing.sparse_coefficients, strict=True
            )
        }
        if routing.sparse_coefficients is not None
        else None
    )
    for degree in range(1, routing.limit + 1):
        bucket = [
            (row, indices) for row, indices in routing.sparse if len(indices) == degree
        ]
        if not bucket:
            continue
        rows_index = torch.tensor(
            [row for row, _ in bucket], device=device, dtype=torch.long
        )
        selected = torch.tensor(
            [indices for _, indices in bucket], device=device, dtype=torch.long
        )
        gathered = bank.index_select(0, selected.reshape(-1)).reshape(
            len(bucket), degree, 128
        )
        if coefficients is None:
            values = gathered.sum(1, dtype=torch.int32).float()
        else:
            signs = torch.tensor(
                [coefficients[row] for row, _ in bucket],
                device=device,
                dtype=torch.int32,
            )
            values = (
                (gathered.to(torch.int32) * signs[:, :, None])
                .sum(1, dtype=torch.int32)
                .float()
            )
        signs = torch.tensor(
            [-1 if row in complement_set else 1 for row, _ in bucket],
            device=device,
            dtype=torch.float32,
        )
        high.index_copy_(0, rows_index, values * signs[:, None])
        sparse_batches += 1
    sums = torch.from_numpy(weights.sum(0, dtype=np.int32)).to(device).float()
    separate_restore = routing.complement if routing.fused_centers is None else ()
    if separate_restore:
        selected = torch.tensor(routing.complement, device=device, dtype=torch.long)
        # Restore HIGH while all values are exact integers, before multiplying
        # by256 and before either source/weight scale. Do not move into offset.
        high.index_copy_(0, selected, high.index_select(0, selected) + sums[None])
    merged.add_(high * 256)
    centers = None
    if offset is None:
        centers = (
            source.centers if routing.fused_centers is None else routing.fused_centers
        )
    elif routing.integer_restore_centers is not None:
        centers = routing.integer_restore_centers
    active_centers = rows if centers is not None else 0
    if centers is not None:
        if routing.gate_integer_centers:
            selected = torch.nonzero(centers != 0, as_tuple=False).reshape(-1)
            active_centers = len(selected)
            if active_centers:
                merged.index_copy_(
                    0,
                    selected,
                    merged.index_select(0, selected)
                    + centers[selected, None] * sums[None],
                )
        else:
            merged.add_(centers[:, None] * sums[None])
    scaled = merged * source.steps[:, None]
    scales = torch.from_numpy(np.ascontiguousarray(weight_steps)).to(device)
    scaled.mul_(scales[None])
    if offset is not None:
        weight_sum = weights.sum(0, dtype=np.int32).astype(np.float32) * weight_steps
        weight_sum = torch.from_numpy(weight_sum).to(device)
        offsets = torch.from_numpy(offset.reshape(rows, 1).copy()).to(device)
        scaled = scaled + offsets * weight_sum[None]
    entries = sum(len(indices) for _, indices in routing.sparse)
    work = dict(
        rows=rows,
        valid_k=routing.valid_k,
        limit=routing.limit,
        logical_low_array_vectors=rows,
        logical_high_array_vectors=len(routing.dense),
        zero_high_rows=routing.zero,
        sparse_high_rows=len(routing.sparse),
        complement_high_rows=len(routing.complement),
        sparse_weight_row_reads=entries,
        sparse_weight_row_payload_bytes=entries * 128,
        sparse_integer_vector_adds=sum(
            max(0, len(indices) - 1) for _, indices in routing.sparse
        ),
        complement_restore_vector_adds=len(separate_restore),
        complement_sumw_vector_uses=len(separate_restore),
        sparse_negation_vectors=sum(row in complement_set for row, _ in routing.sparse),
        prepared_sumw_payload_bytes=128 * 4,
        route_header_bits=rows * 3,
        sparse_index_bits=entries * 8,
        sparse_count_bits=len(routing.sparse) * ceil(log2(routing.limit + 1)),
        host_sparse_gather_batches=sparse_batches,
        host_low_dot_calls=1,
        host_high_dot_calls=int(bool(routing.dense)),
        host_low_dot_rows=host_low_rows,
        host_high_dot_rows=host_high_rows,
        host_dense_high_gather_bytes=len(routing.dense) * 256,
        host_high_fp32_scratch_bytes=rows * 128 * 4,
        additional_policy_matrix_products=0,
        raw_high_degree=list(routing.raw_degrees),
        active_high_degree=list(routing.active_degrees),
    )
    if routing.fused_centers is not None:
        work.update(
            fused_integer_center_products=1,
            fused_complement_rows=len(routing.complement),
            existing_affine_center_vector_uses=rows,
        )
    if coefficients is not None:
        work.update(
            signed_sparse_weight_rows=sum(
                sum(value < 0 for value in signs)
                for signs in routing.sparse_coefficients
            ),
            integer_center_vector_uses=active_centers,
            floating_offset_vector_uses=rows if offset is not None else 0,
        )
    return merged, scaled, work


class Receiver:
    """One projection's receiver, reusing current source routing over N panels.

    Classification uses host reference inspection, not a synthesized controller.
    Source/descriptor costs are counted once; products and local vector service
    repeat over N. Host gather/scatter uses Torch buffers, not a target layout.
    """

    def __init__(self, *, limit, complement=True, fuse_integer_center=False):
        if type(fuse_integer_center) is not bool:
            raise ValueError("integer center fusion requires an explicit Boolean mode")
        self.limit, self.complement = limit, complement
        self.fuse_integer_center = fuse_integer_center
        self.current = self.routing = None
        self.products = {}
        self.sources = dict(
            contexts=0,
            rows=0,
            active_high_bits_inspected=0,
            route_header_bits=0,
            sparse_index_bits=0,
            sparse_count_bits=0,
            raw_degree_histogram=[0] * 257,
            active_degree_histogram=[0] * 257,
        )

    def __call__(self, prepared, weights, scales, *, valid_k, valid_rows):
        from floating_mean_bypass import FloatingSource

        folded = isinstance(prepared, FloatingSource)
        original = prepared.device if folded else prepared
        if self.current is not prepared:
            self.current = prepared
            self.source = DeviceSource(
                original.low[:valid_rows],
                original.high[:valid_rows],
                original.centers[:valid_rows],
                original.steps[:valid_rows],
                (1, valid_rows),
            )
            self.routing = plan(
                self.source,
                valid_k=valid_k,
                limit=self.limit,
                complement=self.complement,
                fuse_integer_center=self.fuse_integer_center and not folded,
            )
            self.sources["contexts"] += 1
            self.sources["rows"] += valid_rows
            self.sources["active_high_bits_inspected"] += valid_rows * valid_k
            if self.routing.fused_centers is not None:
                for name, count in (
                    ("integer_center_scalar_updates", len(self.routing.complement)),
                    ("fused_center_reference_payload_bytes", 4 * valid_rows),
                ):
                    self.sources[name] = self.sources.get(name, 0) + count
            for name, degrees in [
                ("raw_degree_histogram", self.routing.raw_degrees),
                ("active_degree_histogram", self.routing.active_degrees),
            ]:
                for d in degrees:
                    self.sources[name][d] += 1
            new = True
        else:
            assert (
                self.routing.valid_k == valid_k and len(self.source.low) == valid_rows
            )
            new = False
        offset = prepared.offset.reshape(-1)[:valid_rows] if folded else None
        raw, value, work = product(
            self.source, weights, scales, self.routing, offset=offset
        )
        for name, value_count in work.items():
            if type(value_count) is not int or name in ("valid_k", "limit"):
                continue
            self.products[name] = self.products.get(name, 0) + value_count
        if new:
            for name in ("route_header_bits", "sparse_index_bits", "sparse_count_bits"):
                self.sources[name] += work[name]
        return raw, value

    def report(self):
        result = dict(
            limit=self.limit,
            complement=self.complement,
            sources=self.sources,
            products=self.products,
            scope="Source routing once per current K/M group; product service repeated across N. Payloads, vector operations and host calls are separate resources, not cycles or energy. Prepared SUMW residency and descriptor encoding/banking remain explicit implementation costs.",
        )
        if self.fuse_integer_center:
            result["integer_center_fusion_requested"] = True
        return result
