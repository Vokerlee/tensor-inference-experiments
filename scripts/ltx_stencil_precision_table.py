"""Price a frozen mask table indexed by outgoing LTX convolution stencils."""

import argparse
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import round_bf16
from ltx_native_silu_order import MASKS
from ltx_silu_conv_precision_transfer import ROOT, padded, run_studies
from ltx_spatial_precision_masks import BUDGET, ENLARGED, Field


PRIOR = ROOT / "reports/statistics/2026-12-20-ltx-spatial-precision-masks/result.json"
TABLE_BYTES = 32
LOOKUP_TICKS = 2
TICK_LIMIT = 397
SWEEPS = 12


def stencil_classes(shape):
    """Key each source by the exact taps through which its consumers read it."""
    count = int(np.prod(shape))
    sites = np.arange(1, count + 1).reshape(*shape, 1)
    halo = padded(sites)[..., 0]
    reads = np.lib.stride_tricks.sliding_window_view(halo, (3, 3, 3)).reshape(count, 27) - 1
    bits = 1 << np.arange(27)
    membership = {}
    for source in range(count):
        taps = (reads == source) @ bits
        signature = tuple(int(value) for value in np.sort(taps[taps > 0]))
        membership.setdefault(signature, []).append(source)
    keys = sorted(membership)
    coordinates = np.arange(count).reshape(shape)
    regions = [np.isin(coordinates, membership[key]) for key in keys]
    assert np.all(np.sum(regions, axis=0) == 1)
    assert len(keys) * 14 <= TABLE_BYTES * 8
    return keys, regions


def evaluate(field, regions, ids):
    result = field.direct(regions, ids)
    result["peak"] += TABLE_BYTES
    result["ticks"] += LOOKUP_TICKS
    return result


def scalar_error(field, output):
    difference = round_bf16(output).astype(np.float64) - field.target
    return np.mean(difference**2, axis=-1) / field.limit_squared


def table_search(field, regions, seed_ids, *, fixed_size=False):
    choices = []
    for region in regions:
        valid = field.eligible(region, BUDGET - TABLE_BYTES)
        if fixed_size:
            valid = valid[np.all(MASKS[valid] != 1, axis=1)]
        fits = np.all(field.ticks[region.ravel()][:, valid] + LOOKUP_TICKS <= TICK_LIMIT, axis=0)
        choices.append(valid[fits])
    if not all(map(len, choices)):
        return dict(options=list(map(len, choices)), best=None)
    responses = [field.responses(region, ids) for region, ids in zip(regions, choices, strict=True)]
    best = None
    for seed in seed_ids:
        selected = [int(np.argmin(np.count_nonzero(MASKS[ids] != MASKS[seed], axis=1))) for ids in choices]
        output = field.wide.copy()
        for delta, choice in zip(responses, selected, strict=True):
            output += delta[choice]
        for sweep in range(SWEEPS):
            changed = False
            direction = range(len(regions)) if sweep % 2 == 0 else range(len(regions) - 1, -1, -1)
            for i in direction:
                base = output - responses[i][selected[i]]
                ratio = scalar_error(field, base + responses[i])
                misses = np.count_nonzero(ratio > 1, axis=-1)
                excess = np.sum(np.maximum(ratio - 1, 0)**2, axis=-1)
                maximum = np.max(ratio, axis=-1)
                pick = int(np.lexsort((maximum, excess, misses))[0])
                old = selected[i]
                if (misses[pick], excess[pick], maximum[pick]) < (misses[old], excess[old], maximum[old]):
                    changed = True
                    selected[i] = pick
                    output = base + responses[i][pick]
            if not changed:
                break
        ids = [choices[i][choice] for i, choice in enumerate(selected)]
        witness = evaluate(field, regions, ids)
        assert witness["peak"] <= BUDGET and witness["ticks"] <= TICK_LIMIT
        assert witness["local_fail"] == 0
        score = (witness["receiver_fail"], witness["ticks"], witness["peak"], witness["relative_max"])
        if best is None or score < best[0]:
            best = score, witness
    return dict(options=list(map(len, choices)), best=best[1])


def experiment():
    previous = json.loads(PRIOR.read_bytes())
    indexed = {(r["cut"], r["resolution"]): r["experiment"]
               for s in previous["studies"] for r in (s["training"], s["holdout"])}
    frozen = {}
    one_wide = np.flatnonzero((np.count_nonzero(MASKS == 0, axis=1) == 1)
                              & (np.count_nonzero(MASKS == 2, axis=1) == 6))

    def compare(resolution, cut, menus, source, inverses, gain, shift, native, kernel, bias, wide, profile):
        del source
        field = Field(menus, inverses, gain, shift, native, kernel, bias, wide, profile)
        name = cut["name"]
        keys, regions = stencil_classes(native.shape[:-1])
        archived = indexed[name, resolution]
        match = archived["fixed_1664"]["best"]
        reference = field.direct((np.ones(native.shape[:-1], dtype=bool),), match["ids"])
        assert all(reference[k] == match[k] for k in ("peak", "ticks", "local_fail", "receiver_fail"))
        assert reference["peak"] <= ENLARGED
        seeds = [*one_wide, *match["ids"]]
        programs = {}
        for kind, fixed_size in (("general", False), ("fixed_size", True)):
            table = table_search(field, regions, seeds, fixed_size=fixed_size)
            transfer = None
            if resolution == 128:
                frozen[name, kind] = keys, None if table["best"] is None else table["best"]["ids"]
            else:
                training_keys, ids = frozen[name, kind]
                assert keys == training_keys
                if ids is not None:
                    transfer = evaluate(field, regions, ids)
            programs[kind] = dict(table=table, frozen_128=transfer)
        # Re-execute the archived field-aware witness as an information
        # control. Its mask tag costs the same capacity and one extra tick.
        oracle = None
        if archived["oracle"] and archived["oracle"]["best"]:
            baseline = archived["oracle"]["best"]
            sites = np.arange(len(wide)).reshape(native.shape[:-1])
            oracle = field.direct((sites == i for i in range(len(wide))), baseline["ids"])
            assert oracle["peak"] + 32 == baseline["peak"] and oracle["ticks"] + 3 == baseline["ticks"]
            assert oracle["receiver_fail"] == baseline["receiver_fail"]
            oracle = baseline
        print(resolution, name, {mode: (p["table"]["best"] and p["table"]["best"]["receiver_fail"],
                                        p["frozen_128"] and p["frozen_128"]["receiver_fail"])
                                 for mode, p in programs.items()}, flush=True)
        return dict(keys=keys, table_bytes=TABLE_BYTES, lookup_ticks=LOOKUP_TICKS,
                    programs=programs, archived_fixed=reference, archived_oracle=oracle)

    return compare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run_studies(parser.parse_args().output, experiment=experiment())
