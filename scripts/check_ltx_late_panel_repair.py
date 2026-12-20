"""Separate late repair information from the bytes that must survive to use it."""

import argparse
import gzip
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

from array_evidence_audit import round_bf16
from ltx_native_silu_order import MASKS, PANEL, RAW
from ltx_silu_conv_precision_transfer import ROOT, padded, run_studies, windows
from ltx_spatial_precision_masks import Field
from ltx_stencil_precision_table import evaluate, stencil_classes


PRIOR = ROOT / "reports/statistics/2026-12-20-ltx-stencil-precision-table/result.json.gz"
CAPACITY = 1504
LINK = 32


def coverage_floor(failed, options):
    """Least panel count that touches every failed receiver, ignoring values."""
    covers = {sum(1 << bit for bit, dst in enumerate(failed) if dst in sites)
              for _, _, sites in options}
    target = (1 << len(failed)) - 1
    best = {0: 0}
    for mask in range(target):
        if mask not in best:
            continue
        for extra in covers:
            after = mask | extra
            if after != mask:
                best[after] = min(best.get(after, len(failed) + 1), best[mask] + 1)
    return best.get(target)


def late_repair(field, ids):
    shape = field.native.shape[:-1]
    count = len(ids)
    coordinates = np.arange(count).reshape(shape)
    # Padding contains zero values, so distinguish it from source zero.
    reads = np.lib.stride_tricks.sliding_window_view(padded(coordinates[..., None] + 1)[..., 0],
                                                   (3, 3, 3)).reshape(count, 27) - 1
    modes = MASKS[ids].copy()
    corrected = field.native.astype(np.float64).reshape(count, -1).copy()
    for panel, choices in enumerate(modes.T):
        block = slice(panel * PANEL, (panel + 1) * PANEL)
        for mode in (2, 3):
            selected = choices == mode
            corrected[selected, block] += field.deltas[panel][mode].reshape(count, PANEL)[selected]

    def fail(value):
        error = round_bf16(windows(value.reshape(field.native.shape)) @ field.kernel + field.bias) - field.target
        return np.flatnonzero(np.mean(error**2, axis=-1) > field.limit_squared)

    initial = fail(corrected)
    options = []
    for source in np.unique(reads[initial]):
        if source < 0:
            continue
        affected = np.flatnonzero((reads == source).any(axis=1))
        for panel, mode in enumerate(modes[source]):
            if mode >= 2 and np.any(field.deltas[panel][mode].reshape(count, PANEL)[source]):
                options.append((int(source), panel, affected))
    floor = coverage_floor(initial, options)
    assert floor is not None

    def restored(repairs):
        out = corrected.copy()
        for source, panel in repairs:
            block = slice(panel * PANEL, (panel + 1) * PANEL)
            out[source, block] = exact[source, block]
        return out

    exact = field.native.reshape(count, -1)
    # Give the late decision an oracle for failed outputs and for selecting
    # the complete set of implicated sources. Verify the whole receiver
    # again, since restoring one source can expose an earlier cancellation.
    implicated = [(source, panel) for source, panel, _ in options]
    remaining = fail(restored(implicated))
    return dict(initial=initial.tolist(), implicated_sources=len({source for source, _ in implicated}),
                implicated_panels=len(implicated), optimistic_min_panels=floor,
                optimistic_read_bytes=floor * RAW, optimistic_read_ticks=floor * RAW // LINK,
                every_implicated_remaining=remaining.tolist())


def experiment():
    archive = json.loads(gzip.decompress(PRIOR.read_bytes()))
    reference = {row["holdout"]["cut"]: row["holdout"]["experiment"] for row in archive["studies"]}

    def compare(resolution, cut, menus, source, inverses, gain, shift, native, kernel, bias, wide, profile):
        if resolution != 256:
            return {}
        field = Field(menus, inverses, gain, shift, native, kernel, bias, wide, profile)
        saved = reference[cut["name"]]
        keys, regions = stencil_classes(native.shape[:-1])
        assert [list(key) for key in keys] == saved["keys"]
        fixed_size = saved["programs"]["fixed_size"]
        frozen = fixed_size["frozen_128"]
        hindsight = fixed_size["table"]["best"]
        for plan in (frozen, hindsight):
            check = evaluate(field, regions, plan["ids"])
            assert all(check[k] == plan[k] for k in ("peak", "ticks", "receiver_fail", "local_fail"))
            assert plan["peak"] == CAPACITY
        assignments = np.empty(len(source), dtype=int)
        for region, mask in zip(regions, frozen["ids"], strict=True):
            assignments[region.ravel()] = mask
        repair = late_repair(field, assignments)
        assert len(repair["initial"]) == frozen["receiver_fail"]
        raw = saved["archived_fixed"]
        return dict(frozen=frozen, hindsight=hindsight, larger_static=raw, repair=repair,
                    minimum_dedicated_peak=CAPACITY + RAW,
                    archive_sha256=sha256(PRIOR.read_bytes()).hexdigest())

    return compare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run_studies(parser.parse_args().output, experiment=experiment())
