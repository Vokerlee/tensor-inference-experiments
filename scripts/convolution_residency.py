"""Conditional convolution cohort retention and single-context weight events.

This explicit storage/action contract has no bank ports, overlap or chip clocks.
Existing equal-slot replacement baselines supply cold, independently audited
cache traces. Changing cohort geometry does not itself rerun a neural network.
"""

from dataclasses import dataclass

import numpy as np

from operand_replacement import audit_slots, replacement_trace
from spatial_source_packet import align64


@dataclass(frozen=True)
class Layout:
    source_values: int
    source_steps: int
    main_words: int
    inverse_words: int
    raw_words: int
    element_bytes: int = 1
    block: int = 256
    result_metadata_per_region: int = 64
    result_metadata_per_output: int = 0
    row_scratch_per_output: int = 0


# Per common 4x4 output region. F2 has four 2x2 windows. Copies, inverse and
# prefix reservations are explicit rather than claiming only the retained state.
LAYOUTS = {
    "f2-local": Layout(
        64,
        64,
        24,
        0,
        0,
        result_metadata_per_region=352,
        result_metadata_per_output=64,
        row_scratch_per_output=20,
    ),
    "quadratic49": Layout(49, 49, 65, 28, 1),
    "complex46": Layout(46, 26, 104, 48, 2),
    "bf16-f4": Layout(36, 0, 52, 24, 1, element_bytes=2, block=128),
}


@dataclass(frozen=True)
class Contract:
    argument_bytes: int
    result_bytes: int
    encoder_workspace_bytes: int = 262144
    receiver_workspace_bytes: int = 65536
    queue_vectors: int = 8
    padded_source: bool = True

    def __post_init__(self):
        values = (
            self.argument_bytes,
            self.result_bytes,
            self.encoder_workspace_bytes,
            self.receiver_workspace_bytes,
            self.queue_vectors,
        )
        if (
            any(type(v) is not int or v < 0 for v in values)
            or min(self.argument_bytes, self.result_bytes) < 1
            or type(self.padded_source) is not bool
        ):
            raise ValueError(
                "positive budgets and explicit nonnegative reservations required"
            )


@dataclass(frozen=True)
class Context:
    panel: int
    group: int
    order: int
    valid_k: int
    valid_n: int
    region_rows: np.ndarray

    def __post_init__(self):
        if (
            any(
                type(v) is not int or v < 0
                for v in (self.panel, self.group, self.order)
            )
            or type(self.valid_k) is not int
            or not 1 <= self.valid_k <= 256
            or type(self.valid_n) is not int
            or not 1 <= self.valid_n <= 128
            or not isinstance(self.region_rows, np.ndarray)
            or self.region_rows.ndim != 1
            or self.region_rows.dtype.kind not in "iu"
            or not len(self.region_rows)
            or np.any(self.region_rows > 4)
        ):
            raise ValueError(
                "bounded context and complete nonnegative per-region row counts required"
            )


def footprint(method, channels, outputs, regions, slots, contract):
    if method not in LAYOUTS or any(
        type(v) is not int or v < 1 for v in (channels, outputs, regions, slots)
    ):
        raise ValueError("known layout and positive geometry required")
    layout = LAYOUTS[method]
    groups, n = (channels + layout.block - 1) // layout.block, min(outputs, 128)
    width = groups * layout.block if contract.padded_source else channels
    weight_slot = align64(32768 + (512 if layout.source_steps else 0) + 64)
    argument = dict(
        source_code_bytes=align64(
            layout.source_values * regions * width * layout.element_bytes
        ),
        source_scale_bytes=align64(layout.source_steps * regions * groups * 4),
        source_support_bytes=align64(layout.source_values * regions * groups),
        source_row_directory_bytes=align64(8 * regions),
        weight_cache_bytes=slots * weight_slot,
        encoder_workspace_bytes=contract.encoder_workspace_bytes,
    )
    result = dict(
        main_state_bytes=layout.main_words * regions * n * 4,
        inverse_intermediate_bytes=layout.inverse_words * regions * n * 4,
        output_copy_bytes=16 * regions * n * 4,
        raw_prefix_bytes=layout.raw_words * regions * n * 4,
        metadata_bytes=align64(
            layout.result_metadata_per_region * regions
            + layout.result_metadata_per_output * n
        ),
        row_scratch_bytes=align64(layout.row_scratch_per_output * n),
        receiver_workspace_bytes=contract.receiver_workspace_bytes,
        fixed_return_queue_bytes=contract.queue_vectors * 512,
    )
    return dict(
        argument=argument,
        result=result,
        weight_slot_bytes=weight_slot,
        argument_peak_bytes=sum(argument.values()),
        result_peak_bytes=sum(result.values()),
    )


def maximum_cohort(method, channels, outputs, regions, slots, contract):
    lower, upper = 0, regions
    while lower < upper:
        middle = (lower + upper + 1) // 2
        inventory = footprint(method, channels, outputs, middle, slots, contract)
        if (
            inventory["argument_peak_bytes"] <= contract.argument_bytes
            and inventory["result_peak_bytes"] <= contract.result_bytes
        ):
            lower = middle
        else:
            upper = middle - 1
    return lower


def ordered_references(contexts, cohort, *, execution_keys=None):
    if not contexts or type(cohort) is not int or cohort < 1:
        raise ValueError("nonempty complete contexts and positive cohort required")
    regions = len(contexts[0].region_rows)
    keys = [(c.panel, c.group, c.order) for c in contexts]
    if len(set(keys)) != len(keys) or any(
        len(c.region_rows) != regions for c in contexts
    ):
        raise ValueError(
            "unique ordered contexts with the same region coverage required"
        )
    if execution_keys is None:
        order = sorted(range(len(contexts)), key=lambda index: keys[index])
    else:
        execution_keys = tuple(execution_keys)
        if len(execution_keys) != len(keys) or set(execution_keys) != set(keys):
            raise ValueError("a complete unique permutation of semantic keys required")
        positions = {key: index for index, key in enumerate(keys)}
        order = [positions[key] for key in execution_keys]
    if ((regions + cohort - 1) // cohort) * len(contexts) > 1_000_000:
        raise ValueError("bounded reference analysis required")
    references = [
        index
        for first in range(0, regions, cohort)
        for index in order
        if np.any(contexts[index].region_rows[first : first + cohort])
    ]
    return np.asarray(references, np.int32)


def events(method, contexts, cohort, slots, policy, *, execution_keys=None):
    if method not in LAYOUTS:
        raise ValueError("known layout required")
    refs = ordered_references(contexts, cohort, execution_keys=execution_keys)
    # The PE has one persistent RHS context. A different ARG slot alone does
    # not let it skip reprogramming; repeated identical PE context can stay.
    changed = np.ones(len(refs), bool)
    changed[1:] = refs[1:] != refs[:-1]
    programming = refs[changed]
    trace = replacement_trace(programming, slots, policy=policy)
    misses = audit_slots(programming, slots, trace, allow_cold_miss=policy == "cold")
    cold = trace[:, 1] == 0
    element = LAYOUTS[method].element_bytes
    useful = np.asarray([c.valid_k * c.valid_n * element for c in contexts], np.int64)
    scales = np.asarray(
        [c.valid_n * 4 if LAYOUTS[method].source_steps else 0 for c in contexts],
        np.int64,
    )
    arrays = sum(int(c.region_rows.sum()) for c in contexts)
    valid_macs = sum(int(c.region_rows.sum()) * c.valid_k * c.valid_n for c in contexts)
    return dict(
        cohort_context_visits=len(refs),
        pe_program_events=len(programming),
        pe_program_useful_code_bytes=int(useful[programming].sum()),
        pe_program_padded_code_bytes=32768 * len(programming),
        context_scale_delivery_bytes=int(scales[programming].sum()),
        backing_fetch_events=misses,
        backing_fetch_useful_code_bytes=int(useful[programming[cold]].sum()),
        backing_fetch_scale_bytes=int(scales[programming[cold]].sum()),
        backing_fetch_descriptor_bytes=64 * misses,
        backing_fill_padded_slot_bytes=misses
        * align64(32768 + (512 if LAYOUTS[method].source_steps else 0) + 64),
        array_vectors=arrays,
        valid_macs=valid_macs,
        fixed_argument_capacity_bytes=256 * arrays,
        # Ordinary three-product complex returns remain separate. F2 local
        # aggregation returns come from the numerical report, not this function.
        ordinary_fixed_return_capacity_bytes=512 * arrays,
    )
