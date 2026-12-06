"""Matched-source errors for established low-bit formats, without receiving work."""

import numpy as np
import torch

from activation_policies import selection
from array_evidence_audit import array_identity
from integer_microscale_source import CEIL_POLICY, POLICY, encode


FREE_FP4 = "fp4-g32-fp32-scale"
CASES = ("uniform8", "uniform6", "uniform5", "linear5", POLICY, CEIL_POLICY, FREE_FP4)
RECEIVER_COUNTS = frozenset(
    (
        "virtual_sign_product_opportunities",
        "source_step_output_multiplies",
        "declared_padded_source_step_multiplies",
    )
)


def observe(values, *, policies=CASES, encoder=encode):
    """Retain per-row ideal reconstruction SSE, identities and source inventories.

    All policies see identical FP32 [plane,row,K] values, K<=256. Floating-scale
    E2M1 uses the engine's FP32 reconstruction reference, not an INT8 embedding.
    Other cases compare exact decoded code*step in binary64 with the source.
    """
    x = np.asarray(values)
    if (
        x.dtype != np.float32
        or x.ndim != 3
        or min(x.shape) < 1
        or x.shape[-1] > 256
        or not np.isfinite(x).all()
    ):
        raise ValueError("finite FP32 [plane,row,K<=256] groups required")
    shape = x.shape[:-1]
    rows = x.reshape(-1, x.shape[-1])
    source = rows.astype(np.float64)
    energy = np.square(source).sum(axis=-1).reshape(shape)
    saved = {"reference_squared_energy": energy}
    cases = {}
    for policy in policies:
        if policy == FREE_FP4:
            padded = np.pad(rows, ((0, 0), (0, (-rows.shape[-1]) % 32)))
            decoded = selection.quantize_e2m1(torch.from_numpy(padded), 32).numpy()
            reconstructed = decoded[:, : rows.shape[-1]].astype(np.float64)
            groups = len(rows) * ((rows.shape[-1] + 31) // 32)
            counts = dict(
                source_values=x.size,
                range_values=x.size,
                source_fp32_steps=groups,
                proposed_source_layout_bytes=len(rows) * ((4 * rows.shape[-1] + 7) // 8)
                + 4 * groups,
            )
            identity = dict(fp32_reconstruction=array_identity(decoded))
        else:
            # outputs=1 only satisfies the source encoder interface. No receiving
            # fanout is assumed; all resulting output-work counters are omitted.
            result = encoder(rows, outputs=1, policy=policy)
            if result.steps is None:
                decoded = np.ldexp(
                    result.codes.astype(np.float64), result.exponents[..., None]
                )
                identity = dict(exponents=array_identity(result.exponents))
            else:
                decoded = result.codes.astype(np.float64) * result.steps[
                    ..., None
                ].astype(np.float64)
                identity = dict(steps=array_identity(result.steps))
            reconstructed = decoded.reshape(len(rows), -1)[:, : rows.shape[-1]]
            identity["codes"] = array_identity(result.codes)
            counts = {
                key: value
                for key, value in result.counts.items()
                if key not in RECEIVER_COUNTS
            }
        squared = np.square(reconstructed - source).sum(axis=-1).reshape(shape)
        saved[policy + "_error_squared"] = squared
        cases[policy] = dict(
            sum_squared_error=float(squared.sum()),
            relative_l2=(
                float(np.sqrt(squared.sum() / energy.sum())) if energy.sum() else None
            ),
            identities=identity,
            counts=counts,
        )
    return (
        dict(
            shape=list(x.shape),
            source_identity=array_identity(x),
            reference_squared_energy=float(energy.sum()),
            cases=cases,
        ),
        saved,
    )
