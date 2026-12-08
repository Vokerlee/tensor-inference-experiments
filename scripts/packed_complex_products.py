"""Standard two-real-dot complex embedding for a padded K256/N128 interface.

This is a numerical primitive/control, not a new identity or a hardware energy
result. Components share their caller's scale; unequal component scales need
another contract. The caller must pay packing, prepared banks and routing.
"""

from dataclasses import dataclass

import numpy as np

from post_control_batch_dots import direct


@dataclass(frozen=True)
class Prepared:
    real: np.ndarray
    imag: np.ndarray
    channels: int
    outputs: int

    @property
    def payload_bytes(self):
        return self.real.nbytes + self.imag.nbytes


def _components(real, imag, *, outputs=False):
    if (
        not isinstance(real, np.ndarray)
        or not isinstance(imag, np.ndarray)
        or real.dtype != np.int8
        or imag.dtype != np.int8
        or real.ndim != 2
        or real.shape != imag.shape
        or not 1 <= real.shape[1] <= 128
        or not len(real)
        or (outputs and len(real) > 128)
        or np.any(real == -128)
        or np.any(imag == -128)
    ):
        raise ValueError("matching symmetric INT8 component rows with K<=128 required")


def prepare(real, imag):
    """Prepare two2K-by-N matrices from N-by-K component codes, once.

    The matrices contain4KN codes, versus3KN for three Karatsuba banks.
    Caller component arrays are not retained by the returned object.
    """
    _components(real, imag, outputs=True)
    wr = np.concatenate((real, -imag), axis=-1).T.copy()
    wi = np.concatenate((imag, real), axis=-1).T.copy()
    wr.flags.writeable = wi.flags.writeable = False
    return Prepared(wr, wi, real.shape[1], len(real))


def pack(real, imag):
    """One shared R-by-2K source, reused by both ordinary products."""
    _components(real, imag)
    return np.concatenate((real, imag), axis=-1)


@dataclass(frozen=True)
class Products:
    real: np.ndarray
    imag: np.ndarray
    work: dict


def execute(real, imag, prepared):
    _components(real, imag)
    if (
        not isinstance(prepared, Prepared)
        or prepared.channels != real.shape[1]
        or prepared.real.dtype != np.int8
        or prepared.imag.dtype != np.int8
        or prepared.real.shape != (2 * prepared.channels, prepared.outputs)
        or prepared.imag.shape != prepared.real.shape
        or not 1 <= prepared.outputs <= 128
        or np.any(prepared.real == -128)
        or np.any(prepared.imag == -128)
    ):
        raise ValueError(
            "matching prepared K128/N128 symmetric component banks required"
        )
    lhs = pack(real, imag)
    rr, rwork = direct(lhs, prepared.real)
    ii, iwork = direct(lhs, prepared.imag)
    # At K<=128 the complete two-component dot has at most256 products.
    bound = 256 * 127**2
    if np.max(abs(rr), initial=0) > bound or np.max(abs(ii), initial=0) > bound:
        raise ArithmeticError("complex embedding exceeded its exact integer bound")
    vectors = rwork["issued_vectors"] + iwork["issued_vectors"]
    work = {
        key: rwork[key] + iwork[key]
        for key in (
            "issued_vectors",
            "software_integer_matmul_calls",
            "merged_coordinate_vectors",
            "zero_coordinate_rows",
            "zero_weight_coordinate_rows",
        )
    }
    work.update(
        issued_vectors_by_component=[rwork["issued_vectors"], iwork["issued_vectors"]],
        valid_macs=vectors * lhs.shape[1] * prepared.outputs,
        valid_lhs_bytes=vectors * lhs.shape[1],
        weight_contexts=int(rwork["issued_vectors"] > 0)
        + int(iwork["issued_vectors"] > 0),
        programmed_weight_payload_bytes=(
            int(rwork["issued_vectors"] > 0) * prepared.real.nbytes
            + int(iwork["issued_vectors"] > 0) * prepared.imag.nbytes
        ),
        prepared_bank_payload_bytes=prepared.payload_bytes,
        caller_component_code_bytes=real.nbytes + imag.nbytes,
        packed_source_bytes=lhs.nbytes,
        source_packing_scalar_assignments=lhs.size,
        prepared_weight_packing_scalar_assignments=prepared.real.size
        + prepared.imag.size,
        prepared_weight_sign_negations=prepared.channels * prepared.outputs,
        integer_recombine_scalar_additions=0,
        raw_dot_bytes=rr.nbytes + ii.nbytes,
        fixed_return_vectors=vectors,
        padded_argument_bytes=256 * vectors,
        fixed_fp32_return_bytes=512 * vectors,
        padded_product_slots=256 * 128 * vectors,
    )
    return Products(rr, ii, work)
