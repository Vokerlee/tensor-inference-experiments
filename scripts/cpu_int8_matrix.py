"""Bounded CPU INT8/INT32 numerical oracle with explicit grouped FP32 rescaling.

Torch2.11 CPU _int_mm is checked locally; it is not an engine or hardware
performance claim. One integer product per K256 group is followed by W-step
multiply, POT activation rescale, then ordered FP32 addition. A per-row binary
decrement can absorb known inverse normalization without changing integer dots.
Normal-domain checks are expensive reference diagnostics, not the controller.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class IntegerWeights:
    matrices: tuple[torch.Tensor, ...]
    steps: torch.Tensor
    outputs: int


def prepare_weights(codes, steps):
    codes, steps = torch.as_tensor(codes), torch.as_tensor(steps)
    if (
        codes.device.type != "cpu"
        or steps.device.type != "cpu"
        or codes.dtype != torch.int8
        or steps.dtype != torch.float32
        or codes.ndim != 3
        or codes.shape[2] != 256
        or steps.shape != codes.shape[:2]
        or min(codes.shape) < 1
        or not torch.isfinite(steps).all()
        or not (steps > 0).all()
    ):
        raise ValueError(
            "CPU signed8 N/G/256 codes and positive FP32 N/G steps required"
        )
    outputs, groups, _ = codes.shape
    padded = ((outputs + 127) // 128) * 128
    q = torch.zeros((padded, groups, 256), dtype=torch.int8)
    scale = torch.ones((groups, padded), dtype=torch.float32)
    q[:outputs] = codes
    scale[:, :outputs] = steps.T
    return IntegerWeights(
        tuple(q[:, g, :].T.contiguous() for g in range(groups)), scale, outputs
    )


def check_normal(values):
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite grouped arithmetic")
    if torch.any((values != 0) & (values.abs() < torch.finfo(torch.float32).tiny)):
        raise ValueError("subnormal value outside the reference normal domain")


@torch.inference_mode()
def linear(
    codes, exponents, weights, *, row_decrement=None, require_normal=True, observer=None
):
    q, exponent = torch.as_tensor(codes), torch.as_tensor(exponents)
    if (
        q.device.type != "cpu"
        or q.dtype != torch.int8
        or q.ndim != 3
        or q.shape[1:] != (len(weights.matrices), 256)
        or exponent.device.type != "cpu"
        or exponent.shape != q.shape[:2]
        or exponent.dtype not in (torch.int16, torch.int32, torch.int64)
    ):
        raise ValueError("CPU signed8 M/G/256 codes and integer M/G exponents required")
    decrement = (
        torch.zeros(len(q), dtype=torch.int32)
        if row_decrement is None
        else torch.as_tensor(row_decrement)
    )
    if (
        decrement.device.type != "cpu"
        or decrement.shape != (len(q),)
        or decrement.dtype not in (torch.int16, torch.int32, torch.int64)
    ):
        raise ValueError("one integer binary decrement per row required")
    result = torch.zeros((len(q), weights.steps.shape[1]), dtype=torch.float32)
    if not len(q):
        return result[:, : weights.outputs]
    for group, matrix in enumerate(weights.matrices):
        dot = torch._int_mm(q[:, group, :].contiguous(), matrix)
        if observer is not None:
            # Passive experiment callback; never issue another product for it.
            observer(q[:, group, :], dot, weights.outputs)
        # 256 signed8 products have absolute sum <=2**22, so FP32 conversion
        # of every possible partial integer sum is exact.
        weighted = dot.to(torch.float32) * weights.steps[group]
        shift = exponent[:, group].to(torch.int32) - decrement.to(torch.int32)
        partial = torch.ldexp(weighted, shift[:, None])
        if require_normal:
            check_normal(weighted)
            check_normal(partial)
            if torch.any((weighted != 0) & (partial == 0)):
                raise ValueError("underflow to zero during grouped rescaling")
        result.add_(partial)
        if require_normal:
            check_normal(result)
    return result[:, : weights.outputs]


@torch.inference_mode()
def linear_steps(codes, steps, weights, *, require_normal=True, observer=None):
    """The same integer products with an explicit positive FP32 source step.

    Reuses the existing one-group product and W-step retirement. Source-step
    multiplication precedes the ordered K sum; it cannot move after that sum.
    Function-call overhead here is not a target timing or energy estimate.
    """
    q, scale = torch.as_tensor(codes), torch.as_tensor(steps)
    if (
        q.device.type != "cpu"
        or q.dtype != torch.int8
        or q.ndim != 3
        or q.shape[1:] != (len(weights.matrices), 256)
        or scale.device.type != "cpu"
        or scale.dtype != torch.float32
        or scale.shape != q.shape[:2]
        or not torch.isfinite(scale).all()
        or not (scale > 0).all()
    ):
        raise ValueError(
            "CPU signed8 M/G/256 codes and finite positive FP32 M/G steps required"
        )
    result = torch.zeros((len(q), weights.outputs), dtype=torch.float32)
    zero = torch.zeros((len(q), 1), dtype=torch.int16)
    for g, matrix in enumerate(weights.matrices):
        group = IntegerWeights((matrix,), weights.steps[g : g + 1], weights.outputs)
        weighted = linear(
            q[:, g : g + 1],
            zero,
            group,
            require_normal=require_normal,
            observer=observer,
        )
        partial = weighted * scale[:, g, None]
        if require_normal:
            check_normal(partial)
            if torch.any((weighted != 0) & (partial == 0)):
                raise ValueError("underflow to zero during source-step multiplication")
        result.add_(partial)
        if require_normal:
            check_normal(result)
    return result
