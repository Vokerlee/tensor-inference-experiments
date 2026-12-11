"""Joint residual/reference observations on fixed, previously saved outputs.

Products here are offline diagnostics, not extra runtime receiving GEMMs.
Within-invocation preparation is separate from temporal bank reuse, and a
whole-call union budget is separate from a sampled-cohort quality result.
"""

import math

import numpy as np

from norm_probe_ceiling import calibration, coefficient_planes
from paired_probe_payback import BUDGETS, ERROR_RISK_FRACTIONS, TOTAL_RISKS, lower_calibration


BANKS = 1024
COUNTS = tuple(range(1, 128))
SAVED_COUNTS = (1, 8, 16, 24, 32, 42, 63, 96, 127)
COMPARISONS = 32 * 2 * 2 * 3 * 5 * 4 * 127
CONFIDENCE_FAILURE = .01
SCOPES = ("sampled_cohort", "whole_invocation_union")
COUPLINGS = ("shared", "independent")
PREPARATIONS = ("unpaid_bank", "fresh_per_cohort", "reuse16_unverified",
                "reuse64_unverified", "within_invocation")
PRICES = (1., 1.25, 1.5)


def calibration_table(groups):
    if type(groups) is not int or groups < 1:
        raise ValueError("Positive integer row-group count required")
    result = np.empty((2, 3, 5, 127, 2))
    for scope, divisor in enumerate((1, groups)):
        for risk, total in enumerate(TOTAL_RISKS):
            for split, fraction in enumerate(ERROR_RISK_FRACTIONS):
                for c, count in enumerate(COUNTS):
                    result[scope, risk, split, c] = (
                        lower_calibration(count, total * fraction / divisor),
                        calibration(count, total * (1 - fraction) / divisor, "optimized_mgf"),
                    )
    return result


def joint_energies(reference, candidates, shared_seed, independent_seed, *, banks=BANKS, batch=16):
    if (reference.ndim != 2 or candidates.ndim != 3
            or candidates.shape[1:] != reference.shape or min(reference.shape) < 1
            or not np.isfinite(reference).all() or not np.isfinite(candidates).all()
            or banks < 1 or batch < 1 or shared_seed == independent_seed):
        raise ValueError("Finite matching matrices, positive sizes and distinct seeds required")
    modes, rows, columns = candidates.shape
    error = candidates - reference
    combined = np.concatenate((reference, error.reshape(modes * rows, columns)))
    generators = [np.random.Generator(np.random.PCG64(s)) for s in (shared_seed, independent_seed)]
    error_energy = np.empty((modes, banks, 127))
    reference_energy = np.empty((2, banks, 127))
    for first in range(0, banks, batch):
        size = min(batch, banks - first)
        signs = [(2 * g.integers(0, 2, (size, 127, columns), dtype=np.int8) - 1).astype(np.float64)
                 for g in generators]
        products = (combined @ signs[0].reshape(-1, columns).T).reshape(modes + 1, rows, size, 127)
        totals = np.cumsum(np.square(products).sum(axis=1), axis=-1)
        reference_energy[0, first:first + size] = totals[0]
        error_energy[:, first:first + size] = totals[1:]
        independent = (reference @ signs[1].reshape(-1, columns).T).reshape(rows, size, 127)
        reference_energy[1, first:first + size] = np.cumsum(np.square(independent).sum(axis=0), axis=-1)
    return error_energy, reference_energy


def gate(error_energy, reference_energy, lower, upper, tolerance):
    """Reject zero-reference observations, including the zero/zero boundary."""
    return ((reference_energy > 0) & (lower > 0)
            & (error_energy * upper <= tolerance ** 2 * reference_energy * lower))


def admissions(error_energy, reference_energy, table):
    counts = np.empty((len(error_energy), 2, 2, 3, 5, 4, 127), dtype=np.uint16)
    for scope in range(2):
        for risk in range(3):
            for split in range(5):
                lower, upper = table[scope, risk, split].T
                for b, tolerance in enumerate(BUDGETS):
                    selected = gate(error_energy[:, None], reference_energy[None],
                                    lower, upper, tolerance)
                    counts[:, :, scope, risk, split, b] = selected.sum(axis=2)
    return counts


def confidence_rates(counts, banks=BANKS):
    radius = math.sqrt(math.log(2 * COMPARISONS / CONFIDENCE_FAILURE) / (2 * banks))
    rates = counts / banks
    # Descending probability gives ascending cost because accepted is cheaper.
    return np.stack((np.minimum(1, rates + radius), rates, np.maximum(0, rates - radius)), axis=-1)


def price_minima(counts, shape, full_rows, table):
    """Optimize each cost endpoint; this is an offline acquisition oracle."""
    rows, reduction, columns = shape
    if full_rows is not None and (full_rows < rows or full_rows % rows):
        raise ValueError("Full invocation must consist of complete equal-size groups")
    panels = math.ceil(columns / 128)
    planes = coefficient_planes(columns)
    high_k, low_k = math.ceil(reduction / 128), math.ceil(reduction / 256)
    slots = planes * np.arange(1, 128)
    probability = confidence_rates(counts)
    result = np.full(counts.shape[:-1] + (5, 3, 3), np.inf)
    minimizers = np.zeros(result.shape, dtype=np.uint8)
    profiles = []
    for coupling, banks in enumerate((1, 2)):
        resident = 2 * banks * slots * reduction
        memory_legal = (5 * rows * reduction + resident <= 2 * 1024 ** 2)
        # Stage an explicit BF16 view of one original W8 N128 panel.
        # A compact INT8 staging alternative is not silently credited here.
        staged_low_bytes = 3 * rows * reduction + resident + 2 * 128 * reduction
        memory_legal &= staged_low_bytes <= 2 * 1024 ** 2
        legal = ((slots < 128) & memory_legal)[None, None, None, :] & (table[..., 0] > 0)
        high_streams = 1 + (banks * slots + 127) // 128
        for prep, uses in enumerate((None, 1, 16, 64, None if full_rows is None else full_rows // rows)):
            if prep == 4 and full_rows is None:
                continue
            extra = np.zeros(127) if uses is None else banks * np.arange(1, 128) / (rows * uses)
            accepted = high_streams / panels + low_k / high_k + extra
            for p, price in enumerate(PRICES):
                rejected = price + high_streams / panels + extra
                value = rejected[None, None, None, None, None, :, None] + (
                    accepted - rejected)[None, None, None, None, None, :, None] * probability[:, coupling]
                value = np.where(legal[None, :, :, :, None, :, None], value, np.inf)
                result[:, coupling, ..., prep, p, :] = value.min(axis=-2)
                minimizers[:, coupling, ..., prep, p, :] = value.argmin(axis=-2) + 1
        profiles.append(dict(coupling=COUPLINGS[coupling], count42_resident_bank_bf16_bytes=int(resident[41]),
                             count42_high_arguments_bytes=int(5 * rows * reduction + resident[41]),
                             count42_low_staged_arguments_bytes=int(staged_low_bytes[41]),
                             prepared_bank_count=banks, count42_high_input_streams=int(high_streams[41])))
    return result, minimizers, profiles
