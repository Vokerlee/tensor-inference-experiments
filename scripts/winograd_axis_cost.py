"""Conditional F(2,3) axis-subset work, including external output arithmetic.

Dense channel/tap packing, fixed masked tiles and independent executed chunks
are assumed. Counts are not cycles, SRAM transactions, or energy. Weight
preparation, bank conflicts, quantization and transform-state traffic are extra.
"""

from itertools import combinations
from math import prod


def inverse_additions(dimensions: int) -> int:
    """Four additions per 4-to-2 line in the separable inverse graph."""
    if type(dimensions) is not int or not 0 <= dimensions <= 3:
        raise ValueError("zero to three transformed axes required")
    return sum(
        4 * 2**stage * 4 ** (dimensions - stage - 1) for stage in range(dimensions)
    )


def f2_axis_alternatives(call: dict, reduction: int, columns: int = 128) -> list[dict]:
    """Enumerate all legal axis subsets; each untransformed tap joins K.

    The three output schedules share products but differ in emission and
    external adds. Fewer external adds never means free internal accumulation.
    Spatial/temporal tails still execute a full masked transform tile here.
    """
    if (
        type(reduction) is not int
        or reduction < 1
        or type(columns) is not int
        or columns < 1
    ):
        raise ValueError("positive integer interface dimensions required")
    dimensions = call["dimensions"]
    kernel = tuple(call["kernel"])
    if (
        dimensions not in (2, 3)
        or len(kernel) != dimensions
        or call["groups"] != 1
        or any(size not in (1, 3) for size in kernel)
        or any(value != 1 for value in (*call["stride"], *call["dilation"]))
    ):
        return []
    batch, outputs, *extents = call["output_shape"]
    channels = call["channels"]
    if len(extents) != dimensions or min(batch, outputs, channels, *extents) < 1:
        raise ValueError("nonempty matching convolution dimensions required")
    if outputs != call["outputs"]:
        raise ValueError("output shape and declared channels disagree")
    eligible = [axis for axis, size in enumerate(kernel) if size == 3]
    panels = (outputs + columns - 1) // columns
    final_vectors = batch * prod(extents) * panels
    rows = []
    for dimensions in range(len(eligible) + 1):
        for axes in combinations(eligible, dimensions):
            planes = 4**dimensions
            taps = prod(size for axis, size in enumerate(kernel) if axis not in axes)
            logical_reduction = channels * taps
            groups = (logical_reduction + reduction - 1) // reduction
            tiles = batch * prod(
                (size + 1) // 2 if axis in axes else size
                for axis, size in enumerate(extents)
            )
            tile_panels = tiles * panels
            core_partials = tile_panels * planes * groups
            inverse = tile_panels * inverse_additions(dimensions)
            accumulation = tile_panels * planes * (groups - 1)
            spatial_accumulation = tile_panels * 2**dimensions * (groups - 1)
            rows.append(
                {
                    "axes": list(axes),
                    "transformed_dimensions": dimensions,
                    "planes": planes,
                    "output_tiles": tiles,
                    "logical_reduction": logical_reduction,
                    "k_groups": groups,
                    "output_panels": panels,
                    "core_partial_vectors": core_partials,
                    "final_valid_vectors": final_vectors,
                    "inverse_padded_output_vectors": tile_panels * 2**dimensions,
                    "inverse_vector_additions_once_after_k": inverse,
                    "external_k_vector_additions": accumulation,
                    "external_partial_then_inverse_vector_additions": accumulation
                    + inverse,
                    "inverse_each_k_then_spatial_sum_vector_additions": inverse * groups
                    + spatial_accumulation,
                    "core_output_vectors_if_k_retained_internally": tile_panels
                    * planes,
                    "input_transform_scalar_additions_once_per_tile": tiles
                    * channels
                    * taps
                    * dimensions
                    * planes,
                    "input_transform_scalar_additions_if_repeated_per_output_panel": tiles
                    * channels
                    * taps
                    * dimensions
                    * planes
                    * panels,
                    "logical_transformed_weight_values": planes
                    * logical_reduction
                    * outputs,
                    "padded_transformed_weight_values": planes
                    * groups
                    * reduction
                    * panels
                    * columns,
                    "output_interface_bytes_if_each_k_emits_fp32": core_partials
                    * columns
                    * 4,
                    "output_interface_bytes_if_k_retained_internally": tile_panels
                    * planes
                    * columns
                    * 4,
                    "one_tile_plane_payload_bytes": planes * columns * 4,
                    "one_tile_spatial_payload_bytes": 2**dimensions * columns * 4,
                }
            )
    return rows


WORK_DIMENSIONS = (
    "core_partial_vectors",
    "external_partial_then_inverse_vector_additions",
    "input_transform_scalar_additions_once_per_tile",
    "logical_transformed_weight_values",
)


def nondominated(rows: list[dict]) -> list[dict]:
    """Componentwise work frontier; no assumed conversion of adds into joules."""
    return [
        row
        for row in rows
        if not any(
            all(other[key] <= row[key] for key in WORK_DIMENSIONS)
            and any(other[key] < row[key] for key in WORK_DIMENSIONS)
            for other in rows
        )
    ]
