"""Exhaustive B4 mask ceiling on existing fine-code evidence, not a controller.

Retained rows remain fine8; only row omission spends the source budget.
Hypothetical matrix/add work weights are not target cycles or energy.
"""

import argparse
import json
from pathlib import Path
import resource

import numpy as np

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from spatial_energy_budget import align_squares


ROOT = Path(__file__).resolve().parents[1]
RATIOS = ((0, 1), (1, 4), (1, 2), (1, 1), (2, 1), (4, 1), (8, 1))


def mask_inventory():
    masks = (np.arange(32768, dtype=np.uint32) << 1) | 1
    kept = ((masks[:, None] >> np.arange(16, dtype=np.uint32)) & 1).astype(np.uint8)
    retained = kept.sum(1).astype(np.int16)
    adds = np.zeros(len(masks), np.int16)
    for triple in ((1, 4, 5), (2, 8, 10), (3, 9, 11), (6, 12, 14), (7, 13, 15)):
        adds += np.array([0, 2, 6, 8], np.int16)[kept[:, triple].sum(1)]
    return masks, kept, retained, adds


def analyze(codes, exponents, original_widths, tolerance_bits):
    tiles, _, channels = codes.shape
    if (
        not 1 <= tiles <= 64
        or codes.dtype != np.int8
        or original_widths.shape != (tiles, 16)
        or codes.shape[1] != 16
        or channels % 256
        or exponents.shape != (tiles, 16, channels // 256)
        or not np.all(original_widths[:, 0] == 8)
    ):
        raise ValueError(
            "at most64 protected-LL B4 tiles with complete K256 groups required"
        )
    q = codes.reshape(tiles, 16, -1, 256).astype(np.int64)
    groups = q.shape[2]
    norms = np.square(q).sum(-1, dtype=np.int64).astype(np.uint64)
    maximum = np.where(norms > 0, exponents, -10000).max((1, 2))
    maximum = np.where(norms.any((1, 2)), maximum, 0).astype(np.int32)
    low, upper = align_squares(
        norms, exponents.astype(np.int32), maximum[:, None, None]
    )
    ceiling = low.sum((1, 2), dtype=np.uint64) >> tolerance_bits
    cost = upper.sum(-1, dtype=np.uint64)
    assert np.max(cost) < 2**58  # Bound every16-row uint64 subset sum.
    masks, kept, retained, adds = mask_inventory()
    dropped = (1 - kept).astype(np.uint64)
    rows = []
    chosen = np.zeros((tiles, len(RATIOS)), np.uint32)
    frontier = np.full((tiles, 17), -1, np.int16)
    for tile in range(tiles):
        spent = dropped @ cost[tile]
        feasible = spent <= ceiling[tile]
        available = np.flatnonzero(feasible)
        old_mask = sum(int(w > 0) << i for i, w in enumerate(original_widths[tile]))
        old = (old_mask - 1) // 2
        assert feasible[old]
        for count in range(1, 17):
            values = adds[feasible & (retained == count)]
            if len(values):
                frontier[tile, count] = values.min()
        mask, used = 65535, 0
        for index in sorted(range(1, 16), key=lambda i: (int(cost[tile, i]), i)):
            if used + int(cost[tile, index]) <= int(ceiling[tile]):
                used += int(cost[tile, index])
                mask &= ~(1 << index)
        ordered = (mask - 1) // 2
        choices = []
        for j, (num, den) in enumerate(RATIOS):
            score = (
                groups * retained.astype(np.int32) * den + adds.astype(np.int32) * num
            )
            order = np.lexsort(
                (
                    spent[available],
                    adds[available],
                    retained[available],
                    score[available],
                )
            )
            index = available[order[0]]
            chosen[tile, j] = masks[index]
            choices.append(
                dict(
                    ratio=[num, den],
                    mask=int(masks[index]),
                    retained=int(retained[index]),
                    inverse_adds=int(adds[index]),
                    spent=int(spent[index]),
                    score=int(score[index]),
                    original_score=int(score[old]),
                )
            )
        # Equal row benefit implies ascending error cost maximizes drop count.
        assert retained[ordered] == retained[feasible].min()
        rows.append(
            dict(
                tile=tile,
                ceiling=int(ceiling[tile]),
                feasible_masks=int(feasible.sum()),
                original_retained=int(retained[old]),
                original_adds=int(adds[old]),
                ordered_mask=mask,
                ordered_retained=int(retained[ordered]),
                ordered_adds=int(adds[ordered]),
                choices=choices,
            )
        )
    arrays = dict(
        masks=masks,
        retained=retained,
        inverse_adds=adds,
        upper_drop=cost,
        ceilings=ceiling,
        chosen=chosen,
        frontier_min_adds=frontier,
    )
    return rows, arrays, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-evidence", type=Path, required=True)
    parser.add_argument("--tolerance-bits", type=int, choices=range(1, 17), default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "spatial_energy_budget.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    args.packet_evidence = args.packet_evidence.resolve()
    args.packet_evidence.relative_to(ROOT)
    parent = json.loads(args.packet_evidence.read_text())
    assert parent["status"] == "complete"
    native = parent["native_roundtrip"]
    path = (ROOT / native["arrays"]).resolve()
    path.relative_to(ROOT)
    assert digest(path) == native["arrays_sha256"]
    with np.load(path, allow_pickle=False) as data:
        rows, arrays, groups = analyze(
            data["fine_codes"],
            data["fine_exponents"],
            data["widths"],
            args.tolerance_bits,
        )
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    array_path = args.output / "arrays.npz"
    np.savez_compressed(array_path, **arrays)
    summaries = [
        dict(
            ratio=list(ratio),
            retained=sum(r["choices"][j]["retained"] for r in rows),
            inverse_adds=sum(r["choices"][j]["inverse_adds"] for r in rows),
            score=sum(r["choices"][j]["score"] for r in rows),
            original_score=sum(r["choices"][j]["original_score"] for r in rows),
        )
        for j, ratio in enumerate(RATIOS)
    ]
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            parent_report=str(args.packet_evidence.relative_to(ROOT)),
            parent_sha256=digest(args.packet_evidence),
            parent_arrays_sha256=digest(path),
            settings=dict(
                tile_size=4,
                k_groups=groups,
                tolerance_bits=args.tolerance_bits,
                inverse_normalization="folded",
                masks_per_tile=32768,
                ratios=RATIOS,
            ),
            arrays=str(array_path.relative_to(ROOT)),
            arrays_sha256=digest(array_path),
            rows=rows,
            summaries=summaries,
            original_retained=sum(r["original_retained"] for r in rows),
            original_adds=sum(r["original_adds"] for r in rows),
            ordered_retained=sum(r["ordered_retained"] for r in rows),
            ordered_adds=sum(r["ordered_adds"] for r in rows),
            process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            limitations=[
                "Exhaustive offline ceiling is not a cheap hardware controller or measured task quality",
                "One native captured source; not a new whole-network trajectory",
                "Retained rows remain fine8; source code/packet-byte dominance is not established",
                "Sorting/controller work, source encoding, queues, feedback and weight residency are unpriced",
            ],
        ),
    )
    print(
        "ordered",
        sum(r["ordered_retained"] for r in rows),
        "rows; oracle",
        summaries,
        flush=True,
    )


if __name__ == "__main__":
    main()
