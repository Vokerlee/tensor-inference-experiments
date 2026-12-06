"""Known fixed pre-transform headroom controls on an authoritative pixel grid.

Reuses the existing integer reconciliation and F2 add graph. h6 delegates to
the established stripe oracle. This is a fixed control, not a new adaptive
algorithm; error diagnostics compare to the already quantized source only.
"""

from functools import partial

import numpy as np
import torch

from exact_dyadic_packing import normalize_integer
from headroom_window_probe import cells
from producer_exact_winograd import tile_major
from producer_grid_stripes import PreparedStripe, grid_stripe, prepare_stripe
from winograd_headroom_policy import reconcile
from winograd_input_encoding import _axis


def prepare(grid, first, *, headroom):
    if type(headroom) is not int or headroom not in range(7):
        raise ValueError("fixed headroom in0..6 required")
    if headroom == 6:
        return prepare_stripe(grid, first)
    stripe, code, e = window_cells(grid, first)
    aligned, reference = reconcile(code, e, headroom)
    return finish(stripe, first, code, e, aligned, reference, headroom=headroom)


def window_cells(grid, first):
    """Gather one authoritative stripe's four windows; no requantization."""
    stripe = grid_stripe(grid, first)
    windows = stripe.windows(0, 4 * stripe.shape[0], tile=2, padding=0)
    code = cells(windows.codes.numpy())
    e = windows.exponents.numpy()
    e = np.pad(e, ((0, 0), (0, (-e.shape[1]) % 2), (0, 0), (0, 0))).reshape(
        len(e), 1, 32
    )
    return stripe, code, e


def finish(stripe, first, code, e, aligned, reference, *, headroom):
    """One F2 transform after alignment, with offline error diagnostics."""
    image = (
        aligned.reshape(len(aligned), 2, 4, 4, 128)
        .transpose(0, 1, 4, 2, 3)
        .reshape(len(aligned), 256, 4, 4)
    )
    x = torch.from_numpy(image)
    wide = _axis(_axis(x, 2).transpose(-1, -2), 2).transpose(-1, -2)
    wide = wide.permute(2, 3, 0, 1).flatten(0, 1).contiguous().numpy()
    exponents = np.broadcast_to(reference[None], (16, *reference.shape))
    normalized, exponents, trim = normalize_integer(wide, exponents)
    normalized = tile_major(normalized, stripe.shape[0], planes=True)
    exponents = tile_major(exponents, stripe.shape[0], planes=True)
    original = np.ldexp(code.astype(np.float64), e[..., None])
    rebuilt = np.ldexp(aligned.astype(np.float64), reference[..., None, None])
    error = rebuilt - original
    live = np.any(code != 0, axis=-1)
    maximum = np.where(live, e, -10000).max(-1)
    minimum = np.where(live, e, 10000).min(-1)
    spread = np.where(live.any(-1), maximum - minimum, 0)
    levels, counts = np.unique(spread, return_counts=True)
    statistics = dict(
        reconciliation=dict(
            headroom_bits=headroom,
            source_window_allocated_values=aligned.size,
            source_values_changed_by_alignment=int(np.count_nonzero(error)),
            active_scale_cells=int(np.count_nonzero(live)),
            source_positions_requiring_right_shift=int(
                np.count_nonzero(live & (e < reference[..., None]))
            ),
            scale_spread_histogram={
                str(int(k)): int(v) for k, v in zip(levels, counts)
            },
            maximum_scale_spread=int(spread.max(initial=0)),
            encoded_source_energy=float(np.square(original).sum()),
            encoded_source_alignment_sse=float(np.square(error).sum()),
            error_reference="already pixel128 POT8 encoded source; initial producer error excluded",
        ),
        normalization=trim,
    )
    return PreparedStripe(
        first, stripe.shape[1], stripe, normalized, exponents, statistics
    )


def provider(headroom):
    if type(headroom) is not int or headroom not in range(7):
        raise ValueError("fixed headroom in0..6 required")
    return partial(prepare, headroom=headroom)
