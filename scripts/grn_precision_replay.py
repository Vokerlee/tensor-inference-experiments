"""Independent paired-GRN integer replay used by the full-network audit.

No producer wrapper, encoding, prepared-weight helper or Torch integer oracle
is imported. Native surrounding model operations and norm arithmetic retain
their pinned framework owner. Integer products replay through exact FP64 dots.
"""

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as functional

from array_evidence_audit import array_identity, round_bf16
from audit_grn_gain_placement import integer_product, prepare
from spatial_grn_replay import binary


def retained_bytes(rows, channels, bits):
    total = 0
    for start in range(0, channels, 256):
        length = min(256, channels - start)
        strip = rows * (2 + (length * bits + 7) // 8)
        total += (strip + 63) // 64 * 64
    return total


def bf16_count(values):
    if values.shape[-1] % 32:
        return None
    words = (values.view(np.uint32) >> 16).astype(np.uint16).reshape(-1, 32)
    exponents = ((words >> 7) & 255).astype(np.int32)
    maximum = exponents.max(-1)
    escapes = int(
        np.count_nonzero((exponents != 0) & (maximum[:, None] - exponents >= 14))
    )
    return dict(
        cells=len(words),
        escapes=escapes,
        sequential_bytes=48 * len(words) + 2 * len(words) + escapes,
        plane_index_bytes=4 * ((values.shape[-1] + 127) // 128 + 1),
    )


@torch.inference_mode()
def evaluate(values, layer, fixed, case):
    q, s, w, offset = fixed
    x = values.numpy()
    requested = case
    if case == "shape-hybrid4":
        case = "early8-w" if int(np.prod(x.shape[:-1])) >= 4 * len(w) else "bf16-post8"
    g = values.norm(p=2, dim=(1, 2), keepdim=True)
    n = g / (g.mean(-1, keepdim=True) + layer.grn.eps)
    gain = (1 + layer.grn.weight * n).reshape(-1).numpy()
    trace = dict(original_g=g.numpy(), gain=gain)
    codes = exp = dynamic_codes = None
    if case.startswith("early"):
        restored, codes, exp = binary(x, 8)
        trace["source_exponents"] = exp
        if case == "early8-a":
            _, codes, exp = binary(restored * gain, 8)
            trace["matrix_exponents"] = exp
            selected_q, selected_s = q, s
        else:
            assert case == "early8-w"
            reference = w * gain
            dynamic_codes, selected_s, decoded = prepare(reference)
            selected_q = dynamic_codes
            trace["dynamic_weight_steps"] = selected_s
            delta = decoded.astype(np.float64) - reference.astype(np.float64)
            padded = np.pad(np.square(delta), ((0, 0), (0, (-delta.shape[-1]) % 256)))
            trace["dynamic_weight_squared_error"] = padded.reshape(
                len(delta), -1, 256
            ).sum(-1)
        result = (
            integer_product(codes, exp, selected_q, selected_s).reshape(
                *x.shape[:-1], len(w)
            )
            + offset
        )
    elif case.startswith("bf16-post"):
        v = torch.from_numpy(round_bf16(x))
        normalized = v + torch.addcmul(layer.grn.bias, layer.grn.weight, v * n)
        _, codes, exp = binary(normalized.numpy(), int(case[-1]))
        result = (
            integer_product(codes, exp, q, s).reshape(*x.shape[:-1], len(w))
            + layer.fc2.bias.numpy()
        )
        trace["matrix_exponents"] = exp
    elif case == "paired-float":
        result = (
            functional.linear(
                values * torch.from_numpy(gain), torch.from_numpy(w)
            ).numpy()
            + offset
        )
    else:
        assert case == "weights8"
        normalized = values + torch.addcmul(
            layer.grn.bias, layer.grn.weight, values * n
        )
        result = functional.linear(
            normalized, torch.from_numpy(w), layer.fc2.bias
        ).numpy()
    m, c, outputs = int(np.prod(x.shape[:-1])), x.shape[-1], len(w)
    groups, padded_n = (c + 255) // 256, (outputs + 127) // 128 * 128
    expected = dict(
        shape=list(x.shape),
        receiver_outputs=outputs,
        source_identity=array_identity(x),
        output_identity=array_identity(result),
        eps=layer.grn.eps,
        used_original_current_statistics=True,
        normalized_g_identity=array_identity(n.numpy()),
        gain_min=float(gain.min()),
        gain_max=float(gain.max()),
        prebarrier_retained_format_bytes=(
            retained_bytes(m, c, 8)
            if case.startswith("early")
            else x.size * (2 if case.startswith("bf16") else 4)
        ),
        raw_bf16_source_bytes=x.size * 2,
        same_source_lossless_bf16_count=bf16_count(round_bf16(x)),
        original_norm_state_bytes=c * 4,
        prebarrier_quantized_values=m * c if case.startswith("early") else 0,
        current_weight_gain_values=outputs * c if case == "early8-w" else 0,
        current_weight_quantized_values=outputs * c if case == "early8-w" else 0,
        current_activation_gain_values=(
            m * c if case in ("early8-a", "paired-float") else 0
        ),
        postnorm_native_affine_values=(
            m * c if case.startswith("bf16") or case == "weights8" else 0
        ),
        current_matrix_quantized_values=(
            m * c if codes is not None and case != "early8-w" else 0
        ),
        receiving_mathematical_macs=m * c * outputs,
        receiving_padded_products=m * groups * 256 * padded_n,
        integer_output_dots=m * groups * padded_n if codes is not None else 0,
        prepared_context_bytes=groups * padded_n * 260,
        valid_result_fp32_bytes=m * outputs * 4,
        matrix_code_identity=array_identity(codes) if codes is not None else None,
        dynamic_weight_code_identity=(
            array_identity(dynamic_codes) if dynamic_codes is not None else None
        ),
        matrix_zero_codes=(
            int(np.count_nonzero(codes == 0)) if codes is not None else None
        ),
        no_rows_compacted=True,
    )
    if requested == "shape-hybrid4":
        expected.update(
            requested_case=requested, effective_case=case, shape_threshold=4
        )
    return torch.from_numpy(result), expected, trace


@contextmanager
def changed(mlps, bank, case, callback):
    original = {name: layer.forward for name, layer in mlps.items()}

    def replacement(name, layer):
        def forward(values):
            hidden = layer.drop1(layer.act(layer.fc1(values)))
            output, expected, trace = evaluate(hidden, layer, bank[name], case)
            callback(name, expected, trace)
            return layer.drop2(output)

        return forward

    try:
        for name, layer in mlps.items():
            layer.forward = replacement(name, layer)
        yield
    finally:
        for name, layer in mlps.items():
            layer.forward = original[name]
