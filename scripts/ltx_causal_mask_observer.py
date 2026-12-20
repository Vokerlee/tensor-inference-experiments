"""Price a panel-local precision decision before the current record is written."""

import argparse
from pathlib import Path

import numpy as np

from ltx_native_silu_order import CHANNELS, MASKS, PANEL, advance, finish
from ltx_silu_conv_precision_transfer import ROW_LIMIT, padded, run_studies
from ltx_spatial_precision_masks import BUDGET, TAG_BYTES, TAG_TICKS, Field


THRESHOLDS = (0.0, 0.00005, 0.0001, 0.0002, 0.0003, 0.0004,
              0.0006, 0.0008, 0.0012, 0.002, 0.004, None)
OBSERVERS = ("local", "weighted")
PAID_PASSES = 3
TARGET_TICKS = 394
MODE_COUNT = 7


def position_weights(shape, kernel):
    """Compile relative outgoing weight energy, including repeated temporal edges."""
    n = np.prod(shape)
    sites = np.arange(1, n + 1).reshape(*shape, 1)
    halo = padded(sites)[..., 0]
    reads = np.lib.stride_tricks.sliding_window_view(halo, (3, 3, 3)).reshape(n, 27) - 1
    kernel = kernel.reshape(CHANNELS, 27, PANEL)
    weights = np.zeros((n, MODE_COUNT))
    for src in range(n):
        edges = reads == src
        edges = edges[edges.any(axis=1)]
        for panel in range(MODE_COUNT):
            part = kernel[panel * PANEL:(panel + 1) * PANEL].transpose(1, 0, 2).reshape(27, -1)
            combined = edges @ part
            weights[src, panel] = np.sum(combined**2)
    return weights / np.mean(weights, axis=1, keepdims=True)


def choose(row, panel_data, weights, threshold, passes, weighted, profile):
    """Observe only the currently arriving panel until one wide slot is committed."""
    panels, reconstructions = panel_data
    slot = MODE_COUNT - 1
    timeline = (0, 0, 0, (), ())
    seen = False
    last_decision = None
    samples = 0
    for i, panel in enumerate(panels):
        observation = 0
        take_wide = False
        if not seen and i < MODE_COUNT - 1 and threshold is not None:
            current = row[i * PANEL:(i + 1) * PANEL].astype(np.float64)
            narrowed = reconstructions[i][2]
            estimate = np.sum((current - narrowed)**2) * weights[i]
            energy = np.sum(current**2)
            take_wide = estimate >= threshold * max(energy, np.finfo(np.float64).tiny)
            observation = passes
            if weighted and passes:
                # Reserve a separate scalar compare tick when applying
                # the compiled multiplier. The source remains live.
                start = max(i * profile[1], timeline[0])
                timeline = (start + 1, *timeline[1:])
            samples += 1
        if not seen and (take_wide or i == MODE_COUNT - 1):
            slot = i
            seen = True
            last_decision = max(i * profile[1], timeline[0]) + observation * (PANEL // profile[2])
        timeline = advance(timeline, panel, 0 if i == slot and seen else 2, profile, observation)
    assert seen and timeline[-1].count(0) == 1
    measured = finish(timeline, (*profile[:3], 2048))
    assert measured is not None
    index = int(sum(mode * 4**(MODE_COUNT - 1 - i) for i, mode in enumerate(timeline[-1])))
    assert list(timeline[-1]) == MASKS[index].tolist()
    return index, measured["peak"] + TAG_BYTES, measured["ticks"] + TAG_TICKS, samples, last_decision


def replay(field, source, menus, factors, threshold, observer, passes):
    physical = [choose(row, menu, factor, threshold, passes, observer == "weighted", field.profile)
                for row, menu, factor in zip(source, menus, factors, strict=True)]
    ids, peaks, ticks, samples, decisions = zip(*physical, strict=True)
    shape = field.native.shape[:-1]
    coordinates = np.arange(len(source)).reshape(shape)
    outcome = field.direct((coordinates == i for i in range(len(source))), ids)
    check = field.square[np.arange(len(ids)), list(ids)] > CHANNELS * ROW_LIMIT**2
    assert outcome["local_fail"] == int(np.count_nonzero(check))
    return dict(local_fail=outcome["local_fail"], receiver_fail=outcome["receiver_fail"],
                relative_max=outcome["relative_max"], over_capacity=sum(p > BUDGET for p in peaks),
                peak=max(peaks), ticks=max(ticks), wide_index_counts=np.bincount(
                    [MASKS[i].tolist().index(0) for i in ids], minlength=MODE_COUNT).tolist(),
                paid_panels=max(samples), last_decision_tick=max(decisions))


def experiment():
    frozen = {}

    def compare(resolution, cut, menus, source, inverses, gain, shift, native, kernel, bias, wide, profile):
        field = Field(menus, inverses, gain, shift, native, kernel, bias, wide, profile)
        weights = {"local": np.ones((len(source), MODE_COUNT)), "weighted": position_weights(native.shape[:-1], kernel)}
        outcomes = {}
        for observer in OBSERVERS:
            trials = [dict(threshold=value, **replay(field, source, menus, weights[observer], value, observer, PAID_PASSES))
                      for value in THRESHOLDS]
            selected = min(trials, key=lambda x: (x["over_capacity"], x["local_fail"], x["receiver_fail"],
                                                   x["ticks"], x["relative_max"]))
            if resolution == 128:
                frozen[cut["name"], observer] = selected["threshold"]
            threshold = frozen[cut["name"], observer]
            paid = next(row for row in trials if row["threshold"] == threshold)
            outcomes[observer] = dict(threshold=threshold, paid=paid, retrospective=selected,
                                      free=replay(field, source, menus, weights[observer], threshold, observer, 0))
        one_wide_menu = (np.count_nonzero(MASKS == 0, axis=1) == 1) & (np.count_nonzero(MASKS == 2, axis=1) == 6)
        restricted = (field.paid_oracle(2730, allowed=one_wide_menu) if resolution == 256 else None)
        # A recoverable decline can keep an exact row outside the narrow
        # arena. Without a trusted early success bit, preserving all rows
        # has the following write obligation at the stated backing rate.
        print(resolution, cut["name"], {k: v["paid"]["receiver_fail"] for k, v in outcomes.items()}, flush=True)
        return dict(outcomes=outcomes, ticks_reference=TARGET_TICKS, restricted_oracle=restricted,
                    weight_classes=len(np.unique(weights["weighted"], axis=0)),
                    raw_shadow_bytes=len(source) * CHANNELS * 2,
                    raw_shadow_write_floor=len(source) * CHANNELS * 2 // 32)

    return compare


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run_studies(parser.parse_args().output, experiment=experiment())
