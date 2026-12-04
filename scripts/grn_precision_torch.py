"""Paired native-MLP GRN/receiver numerical controls with current statistics.

Only the installed eval-mode NHWC GlobalResponseNormMlp graph is covered.
CPU integer products are numerical oracles. Retained-format byte counts do not
describe Python peak memory, deployed buffers, transfers or accelerator timing.
"""

from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from timm.layers.mlp import GlobalResponseNormMlp
import torch
import torch.nn.functional as functional

from array_evidence_audit import array_identity
from cpu_int8_matrix import IntegerWeights, linear
from grn_gain_placement import Weight, binary, operands, source, weight
from profile_spatial_source_packets import dense_stream_bytes


CASES = (
    "native",
    "weights8",
    "paired-float",
    "bf16-post6",
    "bf16-post8",
    "early8-a",
    "early8-w",
    "shape-hybrid4",
)


@dataclass(frozen=True)
class Pair:
    fixed: Weight
    integer: IntegerWeights
    offset: torch.Tensor


def prepare(mlps):
    bank, records = {}, {}
    for name, layer in mlps.items():
        if (
            not isinstance(layer, GlobalResponseNormMlp)
            or layer.training
            or not isinstance(layer.fc2, torch.nn.Linear)
            or layer.grn.channel_dim != -1
            or layer.fc2.bias is None
            or layer.fc2.weight.device.type != "cpu"
            or layer.fc2.weight.dtype != torch.float32
        ):
            raise ValueError("eval CPU FP32 NHWC GRN MLP and biased Linear required")
        native = layer.fc2.weight.detach().numpy()
        fixed = weight(native)
        offset = functional.linear(
            layer.grn.bias.detach(),
            torch.from_numpy(fixed.values),
            layer.fc2.bias.detach(),
        )
        bank[name] = Pair(fixed, fixed.integer(), offset)
        records[name] = dict(
            shape=list(native.shape),
            original_identity=array_identity(native),
            codes_identity=array_identity(fixed.codes),
            steps_identity=array_identity(fixed.steps),
            reconstructed_identity=array_identity(fixed.values),
            offset_identity=array_identity(offset.numpy()),
            logical_codes_and_steps_bytes=fixed.codes.nbytes + fixed.steps.nbytes,
        )
    return bank, records


def bf16_stream_bytes(values):
    """Existing sequential exponent32 layout plus a producer-N128 plane index.

    Geometry is external. This is a count-only alternative on the same current
    source; it is not another executed neural trajectory or a bank schedule.
    """
    if values.shape[-1] % 32:
        return None
    raw = (values.view(np.uint32) >> 16).astype(np.uint16).reshape(-1, 32)
    top = ((raw & 32767).max(-1) >> 7).astype(np.int16)
    exponent = (raw >> 7) & 255
    tails = int(np.count_nonzero((exponent > 0) & (top[:, None] - exponent >= 14)))
    return dict(
        cells=len(raw),
        escapes=tails,
        sequential_bytes=3 * raw.size // 2 + 2 * len(raw) + tails,
        plane_index_bytes=4 * ((values.shape[-1] + 127) // 128 + 1),
    )


@torch.inference_mode()
def receive(values, layer, pair, case, *, source_encoder=None):
    if case not in CASES or case == "native":
        raise ValueError("an explicit paired comparison case required")
    if (
        values.device.type != "cpu"
        or values.dtype != torch.float32
        or values.ndim != 4
        or len(values) != 1
    ):
        raise ValueError("one CPU FP32 NHWC source required")
    x = values.numpy()
    requested = case
    if case == "shape-hybrid4":
        rows = int(np.prod(x.shape[:-1]))
        case = "early8-w" if rows >= 4 * len(pair.fixed.values) else "bf16-post8"
    g = values.norm(p=2, dim=layer.grn.spatial_dim, keepdim=True)
    encode_source = source if source_encoder is None else source_encoder
    early = encode_source(x, "raw8") if case.startswith("early") else None
    # No current normalization gain is used by the early source encoder.
    n = g / (g.mean(-1, keepdim=True) + layer.grn.eps)
    gamma, beta = layer.grn.weight, layer.grn.bias
    gain = (1 + gamma * n).reshape(-1)
    retained_bf16 = values.to(torch.bfloat16).float()
    trace = dict(original_g=g.numpy().copy(), gain=gain.numpy().copy())
    matrix_codes = matrix_exponents = dynamic = None
    if early is not None:
        placement = "activation" if case == "early8-a" else "weight"
        matrix_codes, matrix_exponents = operands(early, gain.numpy(), placement)
        selected = pair.integer
        if placement == "weight":
            dynamic = weight(pair.fixed.values * gain.numpy())
            selected = dynamic.integer()
            trace["dynamic_weight_steps"] = dynamic.steps.copy()
            reference = (pair.fixed.values * gain.numpy()).reshape(
                len(pair.fixed.values), -1
            )
            delta = dynamic.values.astype(np.float64) - reference.astype(np.float64)
            padded = np.pad(np.square(delta), ((0, 0), (0, (-delta.shape[-1]) % 256)))
            trace["dynamic_weight_squared_error"] = padded.reshape(
                len(delta), -1, 256
            ).sum(-1)
        result = (
            linear(matrix_codes, matrix_exponents, selected).reshape(
                *x.shape[:-1], len(pair.fixed.values)
            )
            + pair.offset
        )
        trace["source_exponents"] = early.exponents.copy()
    elif case.startswith("bf16-post"):
        normalized = retained_bf16 + torch.addcmul(beta, gamma, retained_bf16 * n)
        matrix_codes, matrix_exponents = binary(normalized.numpy(), int(case[-1]))
        result = (
            linear(matrix_codes, matrix_exponents, pair.integer).reshape(
                *x.shape[:-1], len(pair.fixed.values)
            )
            + layer.fc2.bias
        )
    elif case == "paired-float":
        result = (
            functional.linear(values * gain, torch.from_numpy(pair.fixed.values))
            + pair.offset
        )
    else:
        normalized = values + torch.addcmul(beta, gamma, values * n)
        result = functional.linear(
            normalized, torch.from_numpy(pair.fixed.values), layer.fc2.bias
        )
    if matrix_exponents is not None and case != "early8-w":
        trace["matrix_exponents"] = matrix_exponents.copy()
    m, c = int(np.prod(x.shape[:-1])), x.shape[-1]
    outputs = len(pair.fixed.values)
    groups, padded_n = (c + 255) // 256, (outputs + 127) // 128 * 128
    encoded_bytes = (
        dense_stream_bytes(m, c, 8)
        if early is not None
        else (x.size * 2 if case.startswith("bf16") else x.nbytes)
    )
    record = dict(
        shape=list(x.shape),
        receiver_outputs=outputs,
        source_identity=array_identity(x),
        output_identity=array_identity(result.numpy()),
        eps=layer.grn.eps,
        used_original_current_statistics=True,
        normalized_g_identity=array_identity(n.numpy()),
        gain_min=float(gain.min()),
        gain_max=float(gain.max()),
        prebarrier_retained_format_bytes=encoded_bytes,
        raw_bf16_source_bytes=x.size * 2,
        same_source_lossless_bf16_count=bf16_stream_bytes(retained_bf16.numpy()),
        original_norm_state_bytes=g.numel() * 4,
        prebarrier_quantized_values=m * c if early is not None else 0,
        current_weight_gain_values=outputs * c if dynamic is not None else 0,
        current_weight_quantized_values=outputs * c if dynamic is not None else 0,
        current_activation_gain_values=(
            m * c if case in ("early8-a", "paired-float") else 0
        ),
        postnorm_native_affine_values=(
            m * c if case.startswith("bf16") or case == "weights8" else 0
        ),
        current_matrix_quantized_values=(
            m * c if matrix_codes is not None and dynamic is None else 0
        ),
        receiving_mathematical_macs=m * c * outputs,
        receiving_padded_products=m * groups * 256 * padded_n,
        integer_output_dots=m * groups * padded_n if matrix_codes is not None else 0,
        prepared_context_bytes=groups * padded_n * 260,
        valid_result_fp32_bytes=m * outputs * 4,
        matrix_code_identity=(
            array_identity(matrix_codes) if matrix_codes is not None else None
        ),
        dynamic_weight_code_identity=(
            array_identity(dynamic.codes) if dynamic is not None else None
        ),
        matrix_zero_codes=(
            int(np.count_nonzero(matrix_codes == 0))
            if matrix_codes is not None
            else None
        ),
        no_rows_compacted=True,
    )
    if requested == "shape-hybrid4":
        record.update(requested_case=requested, effective_case=case, shape_threshold=4)
    return result, record, trace


@contextmanager
def changed_mlps(mlps, bank, case, records, arrays, *, source_encoder=None):
    originals = {name: layer.forward for name, layer in mlps.items()}

    def replacement(name, layer):
        def forward(values):
            hidden = layer.drop1(layer.act(layer.fc1(values)))
            result, record, trace = receive(
                hidden, layer, bank[name], case, source_encoder=source_encoder
            )
            prefix = f"call{len(records):05d}"
            records.append(
                dict(
                    layer=name + ".grn",
                    receiving_layer=name + ".fc2",
                    trace_prefix=prefix,
                    **record,
                )
            )
            arrays.update({prefix + "-" + key: value for key, value in trace.items()})
            return layer.drop2(result)

        return forward

    try:
        for name, layer in mlps.items():
            layer.forward = replacement(name, layer)
        yield
    finally:
        for name, layer in mlps.items():
            layer.forward = originals[name]
