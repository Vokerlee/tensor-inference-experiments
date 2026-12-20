"""Carry frozen LTX SiLU storage formats into the following native convolution."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest, round_bf16
from audit_ltx_capture import reference_check
from ltx_capture_data import attachment
from ltx_native_silu_order import (
    CAPTURE, CHANNELS, FIXTURE_PROTOCOL, MASKS, PANEL, PROTOCOL, advance,
    bf16_receiver, checkpoint_slices, finish, fixed_lifetimes, modulation_from_slices, panel_pack, silu,
)


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-20-ltx-native-silu-order/result.json"
LIMIT = 40 * 1024**2
ROW_LIMIT = 1 / 32
RELATIVE_LIMIT = 1 / 256
OUTPUT_START = {0: 0, 1: 896}


def capture(directory, report, index):
    meta = report["calls"][index]
    return meta, attachment(directory, meta["arrays"], meta["arrays_sha256"])


def assemble(tiles, positions, shape):
    result = np.empty(shape, dtype=tiles.dtype)
    covered = np.zeros(shape[1:], dtype=bool)
    _, length, height, width = tiles.shape[1:]
    for tile, (batch, t, y, x) in zip(tiles, positions, strict=True):
        assert batch == 0
        region = np.s_[t:t + length, y:y + height, x:x + width]
        assert not covered[region].any()
        result[(slice(None), *region)] = tile
        covered[region] = True
    assert covered.all()
    return np.moveaxis(result, 0, -1)


def padded(field):
    temporal = np.pad(field, ((1, 1), (0, 0), (0, 0), (0, 0)), mode="edge")
    return np.pad(temporal, ((0, 0), (1, 1), (1, 1), (0, 0)))


def windows(field):
    halo = padded(field)
    view = np.lib.stride_tricks.sliding_window_view(halo, (3, 3, 3), axis=(0, 1, 2))
    return np.ascontiguousarray(view.reshape(-1, field.shape[-1] * 27), dtype=np.float64)


def tiles_from_field(field, positions, tile):
    halo = padded(field)
    length, height, width = (n + 2 for n in tile)
    return np.stack([np.moveaxis(halo[t:t+length, y:y+height, x:x+width], -1, 0)
                     for _, t, y, x in positions])


def row_error(value, reference):
    return np.sqrt(np.mean((value.astype(np.float64) - reference)**2, axis=-1))


def evaluate_modes(mask, menus, source, inverses, gain, shift, profile, shape):
    rebuilt = []
    reservations = []
    clocks = []
    capacity = profile[-1]
    measured_profile = (*profile[:3], 2048)
    for (panels, options), row in zip(menus, source, strict=True):
        rebuilt.append(np.concatenate([*(q[i] for q, i in zip(options, mask, strict=True)), row[-PANEL:]]))
        state = (0, 0, 0, (), ())
        for panel, mode in zip(panels, mask, strict=True):
            state = advance(state, panel, mode, measured_profile, 0)
            if state is None:
                break
        outcome = finish(state, measured_profile) if state is not None else None
        reservations.append(outcome["peak"] if outcome else None)
        clocks.append(outcome["ticks"] if outcome else None)
    projected_input = bf16_receiver(np.stack(rebuilt), inverses, gain, shift).reshape(shape)
    peak = max(reservations) if None not in reservations else None
    worst_ticks = max(clocks) if None not in clocks else None
    return projected_input, dict(fitting=sum(x is not None and x <= capacity for x in reservations),
                                 peak=peak, ticks=worst_ticks)


def masks_for(frozen):
    candidates = {
        "wide": (0,) * len(frozen),
        "frozen": frozen,
        "uniform_e4m3": (2,) * len(frozen),
        "uniform_int4": (3,) * len(frozen),
    }
    for i, mode in enumerate(frozen):
        if mode == 2:
            candidates[f"int4_panel_{i}"] = (*frozen[:i], 3, *frozen[i+1:])
    return candidates


def exhaustive_calibration(menus, source, inverses, gain, shift, native, kernel, bias, wide, profile):
    """Enumerate all fixed masks, using linear convolution before BF16 cast."""
    budget = profile[-1]
    plans = [fixed_lifetimes(panels, profile, return_peak=True) for panels, _ in menus]
    peak, ticks = (np.stack(rows).max(axis=0) for rows in zip(*plans, strict=True))
    reference = round_bf16(wide).astype(np.float64)
    reference_rms = np.sqrt(np.mean(reference**2, axis=-1))
    limits = {"absolute": np.full(len(source), ROW_LIMIT),
              "relative": RELATIVE_LIMIT * reference_rms}
    local_square = np.zeros((len(MASKS), len(source)), dtype=np.float64)
    increments = []
    input_abs = float(np.max(np.abs(native)))
    for i in range(len(MASKS[0])):
        part = slice(i * PANEL, (i + 1) * PANEL)
        columns = slice(i * PANEL * 27, (i + 1) * PANEL * 27)
        exact = native[..., part]
        changes = [np.zeros_like(wide), np.zeros_like(wide)]
        for mode in (2, 3):
            values = np.stack([options[i][mode] for _, options in menus])
            output = bf16_receiver(values, inverses, gain[part], shift[part]).reshape(exact.shape)
            input_abs = max(input_abs, float(np.max(np.abs(output))))
            delta = output.astype(np.float64) - exact
            square = np.sum(delta.reshape(-1, PANEL)**2, axis=1)
            local_square[MASKS[:, i] == mode] += square
            changes.append(windows(delta) @ kernel[columns])
        increments.append(np.stack(changes))

    local = np.all(local_square <= CHANNELS * ROW_LIMIT**2, axis=1)
    connected = {name: np.zeros_like(local) for name in limits}
    ambiguous = 0
    count = kernel.shape[0]
    scale = input_abs * np.abs(kernel).sum(axis=0) + np.abs(bias)
    epsilon = np.finfo(np.float64).eps
    term = (4 * count + 8) * epsilon
    # Guard the direct and factored FP64 reductions, including the
    # seven residual additions, before applying the common BF16 cast.
    guard = 16 * term / (1 - term) * scale
    eligible = np.flatnonzero(local & (peak <= 2048))
    for offset in range(0, len(eligible), 64):
        indices = eligible[offset:offset+64]
        approximated = np.broadcast_to(wide, (len(indices), *wide.shape)).copy()
        for i, change in enumerate(increments):
            approximated += change[MASKS[indices, i]]
        low = round_bf16(approximated - guard).astype(np.float64) - reference
        high = round_bf16(approximated + guard).astype(np.float64) - reference
        lower = np.maximum(0, np.maximum(low, -high))
        upper = np.maximum(np.abs(low), np.abs(high))
        upper_square = np.mean(upper**2, axis=-1)
        lower_square = np.mean(lower**2, axis=-1)
        uncertain = {}
        for name, limit in limits.items():
            yes = np.all(upper_square <= limit**2, axis=-1)
            no = np.any(lower_square > limit**2, axis=-1)
            assert not np.any(yes & no)
            connected[name][indices] = yes
            for index in indices[~(yes | no)]:
                uncertain.setdefault(index, []).append(name)
        for index, contracts in uncertain.items():
            ambiguous += 1
            candidate, _ = evaluate_modes(MASKS[index], menus, source, inverses, gain, shift, profile, native.shape)
            direct = round_bf16(windows(candidate) @ kernel + bias)
            error = row_error(direct, reference)
            for name in contracts:
                connected[name][index] = bool(np.all(error <= limits[name]))

    def best(safe, cap=None):
        indices = np.flatnonzero(safe if cap is None else safe & (peak <= cap))
        if not len(indices):
            return None
        order = np.lexsort((indices, ticks[indices], peak[indices])) if cap is None else np.lexsort(
            (indices, peak[indices], ticks[indices]))
        index = indices[order[0]]
        candidate, _ = evaluate_modes(MASKS[index], menus, source, inverses, gain, shift, profile, native.shape)
        checked = row_error(round_bf16(windows(candidate) @ kernel + bias), reference)
        failures = {}
        for name, limit in limits.items():
            failures[name] = int(np.count_nonzero(checked > limit))
            assert (failures[name] == 0) == bool(connected[name][index])
        return dict(mask=MASKS[index].tolist(), ticks=int(ticks[index]), peak=int(peak[index]),
                    conv_max=float(max(checked)), conv_fail=failures)

    summary = dict(masks=len(MASKS), ambiguous=ambiguous,
                   local_at_budget=int(np.count_nonzero(local & (peak <= budget))), local_choice=best(local, budget))
    for name in limits:
        valid = connected[name]
        summary[name + "_at_budget"] = int(np.count_nonzero(valid & (peak <= budget)))
        summary[name + "_choice"] = best(valid, budget)
        summary[name + "_min_capacity"] = best(valid)
        summary[name + "_fitting_masks"] = [
            [int(i), int(peak[i]), int(ticks[i])] for i in np.flatnonzero(valid & (peak <= budget))]
    return summary


def study(resolution, cut, archived, gain, shift, weight, grid_bits, profile, *, held_masks=None, experiment=None):
    directory = CAPTURE / f"ltx-bitchecked-native{resolution}-20261202"
    manifest = directory / "report.json.gz"
    report = json.loads(gzip.decompress(manifest.read_bytes()))
    assert report["capture_matches_native_bytes"]
    assert report["checkpoint"]["revision"] == archived["source"]["revision"]
    assert report["checkpoint"]["weight_sha256"] == archived["source"]["lfs_oid"]
    idx = cut["receiver"]
    receiver, target = capture(directory, report, idx)
    assert receiver["kernel"] == [3, 3, 3] and receiver["stride"] == receiver["dilation"] == [1, 1, 1]
    assert receiver["groups"] == 1 and receiver["output_shape"][0] == 1
    assert receiver["layer"] == weight["layer"]
    shape = tuple(receiver["output_shape"][1:])
    before = []
    for src in cut["sources"]:
        producer, previous = capture(directory, report, src)
        assert tuple(producer["output_shape"][1:]) == shape
        assert np.array_equal(previous["positions"], target["positions"])
        before.append(assemble(previous["native_regions"], previous["positions"], shape))
    field = before[0] if len(before) == 1 else round_bf16(before[0] + before[1])
    native = assemble(target["patches"][:, :, 1:-1, 1:-1, 1:-1], target["positions"], shape)
    assert np.array_equal(tiles_from_field(native, target["positions"], receiver["tile"]), target["patches"])
    source = field.reshape(-1, CHANNELS)
    inverses = 1 / np.sqrt(np.mean(source.astype(np.float64)**2, axis=1, keepdims=True) + 1e-8)
    finite = bf16_receiver(source, inverses, gain, shift).reshape(native.shape)
    assert np.array_equal(finite.view(np.uint32), native.view(np.uint32))
    real = silu(source.astype(np.float64) * inverses * gain + shift)
    menus = [panel_pack(row, gain, shift, inverse[0], received, grid_bits)
             for row, inverse, received in zip(source, inverses, real, strict=True)]

    start = weight["start"]
    interval = slice(start, start + PANEL)
    assert np.array_equal(weight["bias"], target["bias"][interval])
    measured = assemble(target["native_regions"], target["positions"], shape)[..., interval]
    consistency = reference_check(receiver, dict(patches=target["patches"], weight=weight["kernel"],
                                                 bias=weight["bias"], native_regions=target["native_regions"][:, interval]))
    kernel = weight["kernel"].reshape(PANEL, -1).T.astype(np.float64)
    wide_windows = windows(native)
    window_field = wide_windows.reshape(*native.shape[:-1], CHANNELS * 27)
    for patch, (batch, t, y, x) in zip(target["patches"], target["positions"], strict=True):
        assert batch == 0
        length, height, width = receiver["tile"]
        explicit = np.stack([patch[:, a:a+3, b:b+3, c:c+3]
                             for a, b, c in np.ndindex(length, height, width)])
        assert np.array_equal(window_field[t:t+length, y:y+height, x:x+width].reshape(len(explicit), -1),
                              explicit.reshape(len(explicit), -1))
    wide = wide_windows @ kernel + weight["bias"]
    wide_output = round_bf16(wide).reshape(measured.shape)
    native_error = row_error(wide_output, measured)
    native_scale = np.sqrt(np.mean(measured.astype(np.float64)**2, axis=-1))
    assert np.all(native_scale > 0)

    fixed = next(r for r in archived["results"] if r["cut"] == cut["name"] and r["resolution"] == 128)
    frozen = tuple(fixed["fixed_oracle"]["mask"])
    outcomes = {}
    masks = masks_for(frozen)
    if held_masks:
        masks.update(held_masks)
    for key, mask in masks.items():
        candidate, inventory = evaluate_modes(mask, menus, source, inverses, gain, shift, profile, native.shape)
        conv = windows(candidate) @ kernel + weight["bias"]
        conv_output = round_bf16(conv).reshape(measured.shape)
        silu_error = row_error(candidate, native).reshape(-1)
        conv_error = row_error(conv_output, wide_output).reshape(-1)
        conv_scale = np.sqrt(np.mean(wide_output.astype(np.float64)**2, axis=-1)).reshape(-1)
        observed = row_error(conv_output, measured).reshape(-1)
        if key == "wide":
            assert np.array_equal(candidate.view(np.uint32), native.view(np.uint32))
            assert np.array_equal(conv_output.view(np.uint32), wide_output.view(np.uint32))
        if key == "frozen":
            assert inventory["fitting"] == len(source) and inventory["ticks"] == fixed["fixed_oracle"]["mean_ticks"]
        outcomes[key] = dict(mask=mask, **inventory, silu_max=float(max(silu_error)),
                             conv_max=float(max(conv_error)), conv_to_native_max=float(max(observed)),
                             conv_rel_max=float(max(conv_error / conv_scale)),
                             conv_rel_fail=int(np.count_nonzero(conv_error > RELATIVE_LIMIT * conv_scale)),
                             conv_to_native_fail=int(np.count_nonzero(observed > ROW_LIMIT)),
                             silu_fail=int(np.count_nonzero(silu_error > ROW_LIMIT)),
                             conv_fail=int(np.count_nonzero(conv_error > ROW_LIMIT)),
                             conv_only_fail=int(np.count_nonzero((conv_error > ROW_LIMIT) & (silu_error <= ROW_LIMIT))),
                             silu_only_fail=int(np.count_nonzero((silu_error > ROW_LIMIT) & (conv_error <= ROW_LIMIT))))
    return dict(resolution=resolution, cut=cut["name"], rows=len(source), output_channels=[start, start+PANEL],
                capture_sha256=digest(manifest), arrays_sha256={i: report["calls"][i]["arrays_sha256"]
                                                                for i in [*cut["sources"], idx]},
                native_reference_max=float(np.max(native_error)),
                native_reference_relative_max=float(np.max(native_error / native_scale)),
                native_reference_fail=int(np.count_nonzero(native_error > ROW_LIMIT)),
                consistency=consistency, outcomes=outcomes,
                experiment=(experiment(resolution, cut, menus, source, inverses, gain, shift,
                                       native, kernel, weight["bias"], wide, profile)
                            if experiment else None),
                calibration=exhaustive_calibration(menus, source, inverses, gain, shift, native,
                                                   kernel, weight["bias"], wide, profile))


def common_fixed(studies):
    variants = [dict((i, (peak, ticks)) for i, peak, ticks in s["calibration"]["relative_fitting_masks"])
                for s in studies]
    common = set.intersection(*(set(table) for table in variants))
    if not common:
        return dict(count=0, mask=None)

    def cost(index):
        return max(table[index][1] for table in variants), max(table[index][0] for table in variants), index

    ticks, peak, index = min(map(cost, common))
    return dict(count=len(common), mask=MASKS[index].tolist(), ticks=ticks, peak=peak)


def run_studies(output, experiment=None):
    protocol = json.loads(PROTOCOL.read_bytes())
    archived = json.loads(PARENT.read_bytes())
    parent = json.loads((CAPTURE / "owned-parent/report.json").read_bytes())
    assert parent["settings"]["decoder_timestep"] == 0
    cuts = protocol["calls"]
    load, manifest = checkpoint_slices(parent["checkpoint"], LIMIT)
    modulation = modulation_from_slices(load, [c["block"] for c in cuts])
    n = len(manifest["ranges"])
    assert manifest["header_sha256"] == archived["source"]["header_sha256"]
    assert manifest["ranges"] == archived["source"]["ranges"]
    grid_bits = json.loads(FIXTURE_PROTOCOL.read_bytes())["grid_bits"]
    studies = []
    for cut in cuts:
        block = cut["block"]
        layer = parent["calls"][cut["receiver"]]["layer"]
        start = OUTPUT_START[block]
        name = "decoder." + layer
        kernel = load(name + ".weight", (CHANNELS, CHANNELS, 3, 3, 3), rows=PANEL, first_row=start)
        bias = load(name + ".bias", (CHANNELS,), rows=PANEL, first_row=start)
        weight = dict(layer=layer, start=start, kernel=kernel, bias=bias)
        common = (cut, archived, *modulation[block], weight, grid_bits, protocol["profiles"][0])
        low = study(128, *common, experiment=experiment)
        calibration = low["calibration"]
        frozen = {key + "_128": value["mask"] for key, value in calibration.items() if isinstance(value, dict)}
        holdout = study(256, *common, held_masks=frozen, experiment=experiment)
        studies.append(dict(training=low, holdout=holdout, common_relative=common_fixed((low, holdout))))
    assert len(manifest["ranges"]) == n + 4
    all_sites = [study[key] for study in studies for key in ("training", "holdout")]
    output.write_text(json.dumps(dict(parent=digest(PARENT), tolerance=ROW_LIMIT,
                                          relative_tolerance=RELATIVE_LIMIT, checkpoint=manifest,
                                          common_relative=common_fixed(all_sites), studies=studies), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run_studies(parser.parse_args().output)
