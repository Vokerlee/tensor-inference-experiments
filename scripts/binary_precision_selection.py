"""Declared binary source policies, including zero-HIGH fine-grid admission.

This is a numerical source decision, not a service, bank or energy model.
The legacy positive-degree policy is preserved as an explicit comparator.
"""

from dataclasses import dataclass

import numpy as np

from nested_binary_precision import Prepared
from opportunistic_precision import select_refinement


POLICIES = ("binary8", "binary9-s4", "binary9-s4-z0")
ROW_FIELDS = (
    ("selected_degree", np.uint8),
    ("candidate_degree", np.uint16),
    ("live", np.uint8),
    ("fine", np.uint8),
    ("candidate_live", np.uint8),
    ("coarse_live", np.uint8),
    ("base_exponent", np.int16),
    ("selected_exponent", np.int16),
)


@dataclass(frozen=True)
class Selection:
    codes: np.ndarray
    steps: np.ndarray
    precision: np.ndarray
    exponents: np.ndarray
    rows: dict
    statistics: dict


def select(prepared, *, mode):
    if not isinstance(prepared, Prepared) or mode not in POLICIES:
        raise ValueError("a prepared shared source and declared binary policy required")
    coarse, fine = prepared.coarse, prepared.fine
    candidate = np.count_nonzero((fine.codes + 128) // 256, axis=-1)
    fine_live = np.any(fine.codes != 0, axis=-1)
    coarse_live = np.any(coarse.codes != 0, axis=-1)
    if mode == "binary9-s4":
        # Preserve the frozen comparator, including its occupancy restriction.
        legacy = select_refinement(coarse, fine, threshold=4)
        chosen = legacy.precision == 9
    elif mode == "binary9-s4-z0":
        chosen = (candidate <= 4) & fine_live
    else:
        chosen = np.zeros(candidate.shape, bool)
    codes = np.where(chosen[..., None], fine.codes, coarse.codes).astype(np.int32)
    steps = np.where(chosen, fine.steps, coarse.steps).astype(np.float32)
    exponents = (prepared.exponents + (~chosen).astype(np.int16)).astype(np.int16)
    precision = np.where(chosen, 9, 8).astype(np.uint8)
    degree = np.count_nonzero((codes + 128) // 256, axis=-1)
    assert np.all(degree <= (0 if mode == "binary8" else 4))
    rows = dict(
        selected_degree=degree.astype(np.uint8),
        candidate_degree=candidate.astype(np.uint16),
        live=np.any(codes != 0, axis=-1).astype(np.uint8),
        fine=chosen.astype(np.uint8),
        candidate_live=fine_live.astype(np.uint8),
        coarse_live=coarse_live.astype(np.uint8),
        base_exponent=prepared.exponents,
        selected_exponent=exponents,
    )
    return Selection(
        codes,
        steps,
        precision,
        exponents,
        rows,
        dict(
            threshold=0 if mode == "binary8" else 4,
            total_rows=chosen.size,
            fine_rows=int(chosen.sum()),
            zero_high_fine_rows=int((chosen & (degree == 0)).sum()),
            refined_rows=int((degree > 0).sum()),
            sparse_high_entries=int(degree.sum()),
            source_policy=mode,
            source_header_logical_bytes=chosen.size * (1 if mode == "binary8" else 2),
            source_sparse_count_and_entry_bytes=2 * int(degree.sum()),
            header_contract="Selected signed-byte exponent; adaptive modes also store U8 HIGH degree. No separate fine flag is required by the receiving arithmetic.",
        ),
    )
