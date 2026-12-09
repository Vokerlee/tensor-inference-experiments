"""A constructed control-preserving Mamba-2-shaped precision experiment.

This is a numerical test of real-arithmetic bounds, not a trained model, a
finite-arithmetic certificate, or an NPU simulator. All matrix products below
belong to validation. A proposed controller uses only prepared weight norms,
current source statistics and already required controls, never a second GEMM.
"""

from dataclasses import dataclass

import numpy as np


def bf16_values(values):
    """Return the real values of finite BF16 round-to-nearest-even inputs."""
    single = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(single)):
        raise ValueError("finite inputs required")
    bits = single.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    result = rounded.view(np.float32).astype(np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError("BF16 overflow")
    return result


def fp8_levels():
    """Nonnegative finite E4M3FN values, in increasing encoded order."""
    codes = np.arange(127)
    exponent, mantissa = codes >> 3, codes & 7
    return np.where(exponent == 0, mantissa / 512,
                    (1 + mantissa / 8) * np.exp2(exponent - 7))


def fp8_values(values, *, axis):
    """Containing power-of-two scale per row/column and E4M3FN RNE."""
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("finite inputs required")
    maximum = np.max(np.abs(values), axis=axis, keepdims=True)
    safe = np.where(maximum > 0, maximum / 448, 1)
    scale = np.exp2(np.ceil(np.log2(safe)))
    scaled = np.abs(values) / scale
    levels = fp8_levels()
    right = np.minimum(np.searchsorted(levels, scaled), 126)
    left = np.maximum(right - 1, 0)
    low_distance = scaled - levels[left]
    high_distance = levels[right] - scaled
    choose_right = ((high_distance < low_distance)
                    | ((high_distance == low_distance) & ((right & 1) == 0)))
    codes = np.where(choose_right, right, left)
    return np.copysign(levels[codes] * scale, values), scale


def silu(values):
    return values / (1 + np.exp(-values))


def causal_depthwise(values, kernel):
    """Zero initial convolution history; kernel[0] multiplies current input."""
    output = np.zeros_like(values)
    for lag, weights in enumerate(kernel):
        output[lag:] += values[:values.shape[0] - lag] * weights
    return silu(output)


@dataclass(frozen=True)
class Controls:
    decay: np.ndarray
    injection: np.ndarray
    read: np.ndarray
    gate: np.ndarray
    skip: np.ndarray


def controls_from_projection(projection, kernel, dt_bias, rate, skip, heads, width, states):
    """Default all-SSM layout [z, x, B, C, dt], one shared B/C group."""
    expanded = heads * width
    z = projection[:, :expanded]
    xbc = causal_depthwise(projection[:, expanded:2 * expanded + 2 * states], kernel)
    x = xbc[:, :expanded].reshape(-1, heads, width)
    b = xbc[:, expanded:expanded + states]
    c = xbc[:, expanded + states:]
    dt = np.logaddexp(0, projection[:, -heads:] + dt_bias)
    controls = Controls(
        decay=np.exp(-dt * rate),
        injection=dt[:, :, None] * b[:, None, :],
        read=c,
        gate=silu(z),
        skip=skip,
    )
    return x, controls


def scan(content, controls):
    """Fixed-control linear scan, zero initial state, post-update reads."""
    length, heads, width = content.shape
    state = np.zeros((heads, width, controls.read.shape[1]))
    output = np.empty_like(content)
    for t in range(length):
        state *= controls.decay[t, :, None, None]
        state += content[t, :, :, None] * controls.injection[t, :, None, :]
        output[t] = np.einsum("hpn,n->hp", state, controls.read[t])
        output[t] += controls.skip[:, None] * content[t]
    return output.reshape(length, heads * width)


def scan_error_envelope(content_error, controls):
    """Per-state row-norm envelope, O(T*H*N), rather than O(T*H*P*N).

    content_error[t,h] bounds the L2 norm over the P content channels. B/C,
    decay and skip must be identical in both executions. No stochastic or
    independence assumption is made. Initial state errors must be zero here.
    """
    length, heads = content_error.shape
    state = np.zeros((heads, controls.read.shape[1]))
    output = np.empty((length, heads))
    for t in range(length):
        state = (controls.decay[t, :, None] * state
                 + np.abs(controls.injection[t]) * content_error[t, :, None])
        output[t] = state @ np.abs(controls.read[t])
        output[t] += np.abs(controls.skip) * content_error[t]
    return output


@dataclass(frozen=True)
class ProjectionSummary:
    weight_norm: tuple[float, ...]
    residual_norm: tuple[float, ...]


def prepare_projection_summary(weight, encoded_weight, heads, width):
    """Weight-only preparation; SVD cost/storage are not runtime controller work."""
    weight_norm, residual_norm = [], []
    for head in range(heads):
        columns = slice(head * width, (head + 1) * width)
        weight_norm.append(np.linalg.norm(weight[:, columns], ord=2))
        residual_norm.append(np.linalg.norm((weight - encoded_weight)[:, columns], ord=2))
    return ProjectionSummary(tuple(weight_norm), tuple(residual_norm))


def projection_error_envelope(source, encoded, summary):
    """Current row statistics and immutable scalar summaries; no weight access."""
    source_error = np.linalg.norm(source - encoded, axis=1)
    encoded_norm = np.linalg.norm(encoded, axis=1)
    return (source_error[:, None] * np.asarray(summary.weight_norm)
            + encoded_norm[:, None] * np.asarray(summary.residual_norm))


def content_error_envelope(projected_error, kernel, heads, width):
    """Depthwise operator norm by lag, followed by a safe SiLU Lipschitz 3/2.

    |silu'(x)| <= 1 + |x| exp(-|x|) <= 1 + 1/e < 3/2. This deliberately
    bounds the nonlinearity instead of assuming unbiased noise survives it.
    """
    output = np.zeros_like(projected_error)
    for lag, weights in enumerate(kernel[:, :heads * width]):
        gain = np.max(np.abs(weights.reshape(heads, width)), axis=1)
        output[lag:] += projected_error[:projected_error.shape[0] - lag] * gain
    return 1.5 * output


def normalize(values, gate, epsilon):
    gated = values * gate
    return gated / np.sqrt(np.mean(gated * gated, axis=1, keepdims=True) + epsilon)


def output_error_envelope(scan_error, controls, output_weight_norm, epsilon,
                          approximate_scan=None):
    """One RMS group, unit gamma, gate BEFORE norm; absolute output L2 bound.

    Prior mode knows no output norm: it uses the global 1/sqrt(epsilon) bound.
    Posterior mode charges the approximate scan and uses the segment's minimum
    distance from zero. It can require full-block replay; it is not a cheap
    pre-projection policy. Finite arithmetic needs outward-rounded extensions.
    """
    length, heads = scan_error.shape
    width = controls.gate.shape[1] // heads
    gate_gain = np.max(np.abs(controls.gate.reshape(length, heads, width)), axis=2)
    gated_error = np.linalg.norm(gate_gain * scan_error, axis=1)
    if approximate_scan is None:
        lower = np.zeros(length)
    else:
        radius = np.linalg.norm(approximate_scan * controls.gate, axis=1)
        lower = np.maximum(radius - gated_error, 0)
    dimension = heads * width
    norm_gain = np.sqrt(dimension / (lower * lower + dimension * epsilon))
    return output_weight_norm * norm_gain * gated_error


def panel_issues(model_width, *, state_width=128, head_width=64, input_k=128):
    """Illustrative native panel counts per streamed M row, not cycles/energy."""
    expanded = 2 * model_width
    heads = expanded // head_width
    panels = lambda n: (n + 127) // 128
    chunks = lambda k, size: (k + size - 1) // size
    # Role boundaries are prepared separately; do not silently share tail lanes.
    control_panels = panels(2 * state_width + heads)
    x_panels, z_panels = panels(expanded), panels(expanded)
    high = (x_panels + z_panels + control_panels) * chunks(model_width, input_k)
    low = (x_panels + z_panels + control_panels) * chunks(model_width, 256)
    mixed = ((z_panels + control_panels) * chunks(model_width, input_k)
             + x_panels * chunks(model_width, 256))
    output = panels(model_width) * chunks(expanded, input_k)
    replay = x_panels * chunks(model_width, input_k)
    return dict(high_input=high, low_input=low, mixed_input=mixed, output=output,
                high_total=high + output, low_total=low + output,
                mixed_total=mixed + output, replay_content=replay,
                replay_break_even_admission=1 - (high - mixed) / replay)
