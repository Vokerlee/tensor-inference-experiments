"""Source-only format controls; no receiving-error or hardware-energy claim."""

import hashlib

import numpy as np
import torch

from adaptive_sign_extension_packet import pack as pack_full, unpack as unpack_full
from array_evidence_audit import array_identity
from opportunistic_precision import select_refinement
from post_affine_control import encode as affine_encode
from projection_fp8 import quantize as fp8_quantize
from sparse_sign_extension import (
    pack as pack_sparse,
    restore_codes,
    unpack as unpack_sparse,
)
from winograd_precision_control import encode


def observe(values):
    if (
        values.dtype != np.float32
        or values.ndim != 3
        or not 1 <= values.shape[-1] <= 256
    ):
        raise ValueError("FP32 source plane/row/K256 groups required")
    coarse, fine = encode(values, 8), encode(values, 9)
    selected = select_refinement(coarse, fine, threshold=8)
    affine = affine_encode(values, mode="zero-point8")
    fp8, fp8_step, _ = fp8_quantize(torch.from_numpy(values))
    reconstructions = {
        "symmetric8": coarse.codes.astype(np.float64) * coarse.steps[..., None],
        "symmetric9": fine.codes.astype(np.float64) * fine.steps[..., None],
        "adaptive9-s8": selected.codes.astype(np.float64) * selected.steps[..., None],
        "zero-point8": (affine.codes.astype(np.float64) + affine.centers[..., None])
        * affine.steps[..., None],
        "fp8-e4m3-pot": fp8.float().numpy().astype(np.float64),
    }
    saved = {
        "reference_squared_energy": np.square(values.astype(np.float64)).sum(axis=-1),
        "selected_fine": selected.precision == 9,
        "fine_degree": np.count_nonzero(
            (fine.codes < -128) | (fine.codes > 127), axis=-1
        ).astype(np.uint16),
    }
    errors = {}
    energy = float(saved["reference_squared_energy"].sum())
    for name, reconstructed in reconstructions.items():
        sse = np.square(reconstructed - values.astype(np.float64)).sum(axis=-1)
        saved[name + "_error_squared"] = sse
        errors[name] = dict(
            sum_squared_error=float(sse.sum()),
            relative_l2=float(np.sqrt(sse.sum() / energy)) if energy else None,
        )
    headers = {"symmetric9": [], "adaptive9-s8": []}
    low_hashes = {name: hashlib.sha256() for name in headers}
    for name, source, packer, parser in [
        ("symmetric9", fine, pack_full, unpack_full),
        ("adaptive9-s8", selected, pack_sparse, unpack_sparse),
    ]:
        for q, step in zip(
            source.codes.reshape(-1, values.shape[-1]), source.steps.flat, strict=True
        ):
            packet = packer(q, step)
            low, flags, decoded_step = parser(packet)
            np.testing.assert_array_equal(restore_codes(low, flags), q)
            assert step.view(np.uint32) == decoded_step.view(np.uint32)
            low_hashes[name].update(packet.low)
            headers[name].append(packet.header)
        saved[name + "_headers"] = np.frombuffer(b"".join(headers[name]), np.uint8)
    rows = fine.steps.size
    k = values.shape[-1]
    active = np.any(values != 0, axis=-1)
    rejected = active & (selected.precision != 9)
    degree = saved["fine_degree"]
    return (
        dict(
            shape=list(values.shape),
            source_identity=array_identity(values),
            source_values=values.size,
            source_rows=rows,
            active_rows=int(active.sum()),
            source_fp32_bytes=values.nbytes,
            source_bf16_exact_values=int(
                np.count_nonzero((values.view(np.uint32) & 65535) == 0)
            ),
            nonnegative_active_rows=int(
                np.count_nonzero(active & np.all(values >= 0, axis=-1))
            ),
            nonpositive_active_rows=int(
                np.count_nonzero(active & np.all(values <= 0, axis=-1))
            ),
            selected_fine_rows=int((selected.precision == 9).sum()),
            full9_overflow_values=int(degree.sum()),
            full9_degree_histogram=np.bincount(degree.ravel(), minlength=257).tolist(),
            full9_bitmap_rows=sum(h[4] == 32 for h in headers["symmetric9"]),
            full9_index_rows=sum(h[4] != 32 for h in headers["symmetric9"]),
            full9_header_bytes=saved["symmetric9_headers"].nbytes,
            s8_header_bytes=saved["adaptive9-s8_headers"].nbytes,
            source_low_payload_bytes=values.size,
            logical_uniform_native9_payload_and_scale_bytes=rows
            * ((9 * k + 7) // 8 + 4),
            logical_mixed_native8_9_payload_scale_mode_bytes=int(
                np.where(degree > 0, (9 * k + 7) // 8, k).sum() + 5 * rows
            ),
            logical_symmetric8_payload_and_scale_bytes=values.size + 4 * rows,
            logical_zero_point8_payload_and_scale_z_bytes=values.size + 5 * rows,
            logical_fp8_payload_and_fp32_scale_bytes=values.size + 4 * rows,
            actual_full9_low_sha256=low_hashes["symmetric9"].hexdigest(),
            actual_s8_low_sha256=low_hashes["adaptive9-s8"].hexdigest(),
            source_code_identities={
                "symmetric8": array_identity(coarse.codes),
                "symmetric9": array_identity(fine.codes),
                "adaptive9-s8": array_identity(selected.codes),
                "zero-point8": array_identity(affine.codes),
            },
            source_step_identities={
                "symmetric8": array_identity(coarse.steps),
                "symmetric9": array_identity(fine.steps),
                "adaptive9-s8": array_identity(selected.steps),
                "zero-point8": array_identity(affine.steps),
                "fp8-e4m3-pot": array_identity(fp8_step.numpy()),
            },
            ideal_source_errors=errors,
            reference_squared_energy=energy,
            projected_full9_active_encoding_visits=int(active.sum()) * k,
            projected_s8_active_encoding_visits=(
                int(active.sum()) + int(rejected.sum())
            )
            * k,
            projected_s8_failed_trial_extra_visits=int(rejected.sum()) * k,
        ),
        saved,
    )
