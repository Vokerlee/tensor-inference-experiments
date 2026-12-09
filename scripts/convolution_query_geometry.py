"""Whole-pixel source atoms and tap-major implicit-convolution query groups."""

from math import gcd

import numpy as np


def query_groups(channels, *, height=6, width=6, kernel=3, lanes=256):
    """Return source-atom IDs for each valid window and unpadded K group.

    Each atom belongs to one source pixel. Its channel width divides both C
    and the physical K width, so no query contains a fraction of an atom.
    Spatial padding, dilation and strides other than one are outside this helper.
    """
    if min(channels, height, width, kernel, lanes) < 1:
        raise ValueError("positive convolution dimensions required")
    if kernel > min(height, width):
        raise ValueError("kernel exceeds source extent")
    atom_size = gcd(channels, lanes)
    atoms_per_pixel = channels // atom_size
    taps = kernel * kernel * atoms_per_pixel
    output_h, output_w = height - kernel + 1, width - kernel + 1
    windows = []
    for row in range(output_h):
        for column in range(output_w):
            windows.append([
                ((row + y) * width + column + x) * atoms_per_pixel + channel
                for y in range(kernel) for x in range(kernel)
                for channel in range(atoms_per_pixel)
            ])
    windows = np.asarray(windows, dtype=np.int32)
    per_group = lanes // atom_size
    return atom_size, [windows[:, start:min(start + per_group, taps)]
                       for start in range(0, taps, per_group)]


def source_atoms(patches, atom_size):
    """View NCHW patches as pixel-major source cells; preserve actual values."""
    if patches.ndim != 4 or patches.shape[1] % atom_size:
        raise ValueError("NCHW patches divisible by the source atom required")
    return patches.transpose(0, 2, 3, 1).reshape(len(patches), -1, atom_size)


def has_spatial_context(atom_ids, channels, atom_size):
    pixels = atom_ids // (channels // atom_size)
    return np.any(pixels != pixels[:, :1], axis=-1)


def padded_layer_scope(input_shape, output_shape, *, lanes=256):
    """Count 3x3/s1/p1 groups with at least two nonpadding source pixels.

    Partition output positions by their set of valid taps. This handles borders
    exactly without allocating a tensor proportional to the full spatial size.
    The counts describe a direct fixed-width execution, not Winograd or energy.
    """
    batch, channels, height, width = input_shape
    out_batch, outputs, out_h, out_w = output_shape
    if batch != out_batch or (height, width) != (out_h, out_w):
        raise ValueError("equal-spatial 3x3/s1/p1 convolution required")
    if min(*input_shape, *output_shape, lanes) < 1:
        raise ValueError("positive dimensions required")
    groups = [(start, min(start + lanes, 9 * channels))
              for start in range(0, 9 * channels, lanes)]
    row_classes, column_classes = {}, {}
    for position in range(height):
        valid = tuple(0 <= position + tap - 1 < height for tap in range(3))
        row_classes[valid] = row_classes.get(valid, 0) + 1
    for position in range(width):
        valid = tuple(0 <= position + tap - 1 < width for tap in range(3))
        column_classes[valid] = column_classes.get(valid, 0) + 1
    mixed_groups = live_products = mixed_products = 0
    for valid_y, y_count in row_classes.items():
        for valid_x, x_count in column_classes.items():
            positions = batch * y_count * x_count
            for start, end in groups:
                live = [max(0, min(end, (tap + 1) * channels) - max(start, tap * channels))
                        for tap in range(9) if valid_y[tap // 3] and valid_x[tap % 3]]
                nonzero = [count for count in live if count]
                live_products += positions * sum(nonzero)
                if len(nonzero) >= 2:
                    mixed_groups += positions
                    mixed_products += positions * sum(nonzero)
    panels = (outputs + 127) // 128
    return dict(direct_k256_vectors=batch * height * width * panels * len(groups),
                mixed_spatial_k256_vectors=mixed_groups * panels,
                nominal_scalar_products=batch * height * width * outputs * channels * 9,
                nonpadding_scalar_products=live_products * outputs,
                mixed_spatial_nonpadding_scalar_products=mixed_products * outputs)
