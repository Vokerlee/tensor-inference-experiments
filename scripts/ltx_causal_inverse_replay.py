"""Replay byte-safe causal inverse choices on learned convolution products."""

import argparse
from array import array
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from math import ldexp, sqrt
from pathlib import Path

from causal_inverse_precision import (
    BF16, FP32, HALF, HYBRID, POT8, WidthController, actual_format, actual_radius, controls,
    encode, float32, observations,
)
from inverse_state_schedule import evaluate, expression, identity
from inverse_rounding_certificate import RoundingEnvelope, relative, rms_site
from ltx_banked_lowering_schedule import load
from ltx_certified_inverse_service import compute as price_completion
from ltx_common_mode_gate import NATIVE, forward_offsets, read_files
from ltx_inverse_precision_state import norm_view, read_operator, squared, squared_error
from ltx_lowering_receiver_comparison import ARCHIVE, contrast
from ltx_norm2_lowering_comparison import CONFIG
from ltx_sparse_result_frontier import archive_row


MODES = ("fixed", "bf16", "float", "integer", "fixed_half", "hybrid", "hybrid_int")


def execute(planes, controller, fixed=None, fixed_mode=BF16, phases=None):
    state = ()
    live = {}
    counts = Counter()
    forecast = None
    peak_bytes = 0
    channels = len(planes[0])
    group_lengths = tuple(min(32, channels - offset) for offset in range(0, channels, 32))
    envelope = RoundingEnvelope(controller.nodes, controller.sinks, group_lengths)
    compressed = frozenset(fixed["compressed"]) if fixed else ()
    for stage, (node, before, after) in enumerate(controller.events):
        if node < controller.leaves:
            values = planes[node]
            if phases is not None:
                phase = phases[node]
            peak_bytes = max(peak_bytes, 512 + controller.occupied(before, state))
        else:
            left, right = controller.nodes[node - controller.leaves]
            a, b = live[identity(left)], live[identity(right)]
            if left < 0:
                values = [float32(y - x) for x, y in zip(a, b, strict=True)] if right >= 0 else [
                    float32(-x - y) for x, y in zip(a, b, strict=True)]
            else:
                values = [float32(x - y) for x, y in zip(a, b, strict=True)] if right < 0 else [
                    float32(x + y) for x, y in zip(a, b, strict=True)]
            for key in before - after:
                del live[key]
        options = controller.table[stage, state]
        if fixed and fixed_mode == HALF:
            queried = node in compressed
        else:
            queried = (not fixed and len(options) > 1) or any(row[0] in (HALF, HYBRID, POT8) for row in options)
        peak = max(map(abs, values)) if queried else 0.0
        if queried:
            if peak > 2.0**120:
                raise ValueError("compact conversion requires finite headroom")
            counts["range_reductions"] += 1
            if phases is not None:
                phase["ranges"] += 1
        if fixed:
            target = fixed_mode if node in compressed else FP32
            chosen = next(option for option in options if option[0] == target)
            if target == HALF and peak > 65504.0:
                raise OverflowError("the fixed binary16 state exceeds its declared range")
        else:
            proxy_mode = controller.modes[1]
            scale = actual_radius(peak, proxy_mode)
            if forecast is None and queried:
                forecast = scale
            chosen = controller.choose(stage, state, peak, forecast or 0.0)
            if queried:
                forecast += (scale - forecast) * 0.25
            counts["adaptive_nodes"] += len(options) > 1
            if phases is not None:
                phase["decisions"] += len(options) > 1
        mode, state, _ = chosen
        live[node] = encode(values, mode, peak)
        measured = peak if queried else None
        if measured is None and node < controller.leaves:
            measured = max(map(abs, values))
            counts["certificate_only_ranges"] += 1
            if phases is not None:
                phase["extra_ranges"] += 1
        envelope.visit(node, mode, measured, values, live[node])
        if mode != FP32:
            counts["certificate_residual_lanes"] += len(values)
            if phases is not None:
                phase["conversions"] += 1
        actual = actual_format(peak, mode)
        counts[actual] += 1
        peak_bytes = max(peak_bytes, controller.occupied(after, state))
    assert live.keys() == set(controller.sinks) and peak_bytes <= controller.budget
    counts["peak_data_bytes"] = peak_bytes
    return tuple(live[key] for key in controller.sinks), counts, envelope


def certification(candidate, ideal, sites, pairs, channels):
    actual = dict(spatial=candidate, contrast=contrast(candidate, 1), norm2=norm_view(candidate, channels))
    exact = dict(spatial=ideal, contrast=contrast(ideal, 1), norm2=norm_view(ideal, channels))
    radial = [rms_site(sqrt(squared(candidate[x::32])), sqrt(sites[x]), channels) for x in range(32)]
    numerator = dict(spatial=sum(sites), contrast=sum(pairs), norm2=sum(a for a, _ in radial))
    limit = dict(spatial=relative(numerator["spatial"], squared(candidate)),
                 contrast=relative(numerator["contrast"], squared(actual["contrast"])))
    norm_lower = sum(b for _, b in radial)
    limit["norm2"] = sqrt(numerator["norm2"] / norm_lower) if norm_lower else None
    truth = {}
    for cut in actual:
        error = squared_error(actual[cut], exact[cut])
        ref = squared(exact[cut])
        assert error <= numerator[cut] * (1.0 + 1e-10) + 1e-23
        truth[cut] = sqrt(error / ref) if ref else (0.0 if error == 0 else None)
        if limit[cut] is not None and truth[cut] is not None:
            assert truth[cut] <= limit[cut] * (1.0 + 1e-10) + 1e-12
    return dict(bound=limit, actual=truth)


def replay(row, schedules, encoded_index, native_index):
    planes, bias, reference, direct, archived = read_operator(row, encoded_index, native_index)
    regions, channels = row["samples"], row["outputs"]
    width = 32 * channels
    plane_step = regions * 8 * channels
    wide_expression = expression("vertical")
    result = []
    for region in range(regions):
        start = region * width
        outputs = {mode: array("f", [0.0]) * width for mode in MODES}
        ideal = array("d", [0.0]) * width
        wide = array("f", [0.0]) * width
        work = {mode: Counter() for mode in MODES}
        phases = {mode: defaultdict(lambda: defaultdict(Counter)) for mode in MODES}
        sites = {mode: [0.0] * 32 for mode in MODES}
        pairs = {mode: [0.0] * 16 for mode in MODES}
        certified_sites = {kind: {mode: [0.0] * 32 for mode in MODES} for kind in ("whole", "segments")}
        certified_pairs = {kind: {mode: [0.0] * 16 for mode in MODES} for kind in ("whole", "segments")}
        for tile in range(8):
            source = archive_row("spatial-f2", region, regions, tile, 0)
            base = forward_offsets(channels, 0, (tile % 4) * 2 + tile // 4)
            addresses = [plane * plane_step + source * channels for plane in range(16)]
            for channel in range(0, channels, 128):
                stop = min(channel + 128, channels)
                panel = [planes[address + channel:address + stop] for address in addresses]
                panel_bias = bias[channel:stop]
                bias_peak = max(map(abs, panel_bias))
                positions = (base, base + 1, base + 4, base + 5)
                # This same plane shadow is the input of the wider fallback.
                # Replay it independently of the acceptance policy so the
                # accuracy of every possible replacement can be checked.
                for lane, b in enumerate(panel_bias):
                    spatial = evaluate([vector[lane] for vector in panel], *wide_expression)
                    for position, value in zip(positions, spatial, strict=True):
                        wide[position + (channel + lane)*32] = float32(value + b)
                for mode in MODES:
                    active = schedules[{"fixed": "bf16", "fixed_half": "float"}.get(mode, mode)]
                    fixed = schedules["fixed"] if mode in ("fixed", "fixed_half") else None
                    values, counts, envelope = execute(panel, active, fixed, HALF if mode == "fixed_half" else BF16,
                                                       phases=phases[mode][channel//128])
                    peak = counts.pop("peak_data_bytes")
                    work[mode]["peak_data_bytes"] = max(work[mode]["peak_data_bytes"], peak)
                    work[mode].update(counts)
                    spatial_bound, contrast_bound = envelope.outputs(bias_peak)
                    for position, lanes, bound in zip(positions, values, spatial_bound, strict=True):
                        for index, value in enumerate(lanes, channel):
                            outputs[mode][position + index * 32] = float32(value + bias[index])
                        sites[mode][position] += (stop - channel) * bound**2
                    for position, bound in zip((base//2, (base+4)//2), contrast_bound, strict=True):
                        pairs[mode][position] += (stop - channel) * bound**2
                    for kind, (spatial_energy, contrast_energy) in envelope.energy_outputs(bias_peak).items():
                        for position, energy in zip(positions, spatial_energy, strict=True):
                            certified_sites[kind][mode][position] += energy
                        for position, energy in zip((base//2, (base+4)//2), contrast_energy, strict=True):
                            certified_pairs[kind][mode][position] += energy
                    if mode == "fixed":
                        for position, lanes in zip(positions, envelope.ideal(panel, panel_bias), strict=True):
                            for index, value in enumerate(lanes, channel):
                                ideal[position + index * 32] = value
        certified = {mode: certification(outputs[mode], ideal, sites[mode], pairs[mode], channels) for mode in MODES}
        energy_certificates = {
            kind: {mode: certification(outputs[mode], ideal, certified_sites[kind][mode],
                                       certified_pairs[kind][mode], channels)["bound"] for mode in MODES}
            for kind in certified_sites
        }
        ideal_normalized = norm_view(ideal, channels)
        wide_relative = sqrt(squared_error(norm_view(wide, channels), ideal_normalized) / squared(ideal_normalized))
        assert wide_relative <= 1 / 512
        ref = reference[start:start + width]
        outputs.update(direct=direct[start:start+width], archived=archived[start:start+width])
        references = dict(spatial=ref, contrast=contrast(ref, 1), norm2=norm_view(ref, channels))
        errors = {}
        for mode, value in outputs.items():
            views = dict(spatial=value, contrast=contrast(value, 1), norm2=norm_view(value, channels))
            errors[mode] = {cut: squared_error(vector, references[cut]) for cut, vector in views.items()}
        result.append(dict(operator=row["operator"], region=region, channels=channels,
                           reference={cut: squared(vector) for cut, vector in references.items()},
                           errors=errors, work=work, phases=phases, certificate=certified,
                           energy_certificates=energy_certificates,
                           wide_replay_relative_norm2=wide_relative,
                           shadow_bytes=8 * ((channels + 127) // 128) * 16 * 512))
    return result


def stress_geometry(ledger, schedules, encoded_index, native_index):
    """Change only the common power-of-two units of a learned plane cohort."""
    records = []
    for row in ledger["operators"]:
        if row["operator"] not in (1, 23, 34):
            continue
        products, bias, _, _, _ = read_operator(row, encoded_index, native_index)
        channels = row["outputs"]
        plane_stride = row["samples"] * 8 * channels
        for tile in (0, 3, 5, 7):
            source = archive_row("spatial-f2", 0, row["samples"], tile, 0)
            for panel_index in sorted({0, (channels - 1) // 128}):
                first = 128 * panel_index
                end = min(first + 128, channels)
                pl = [products[p*plane_stride + source*channels + first:p*plane_stride + source*channels + end]
                      for p in range(16)]
                panel_bias = bias[first:end]
                controller = schedules["float"]
                ideal = RoundingEnvelope(controller.nodes, controller.sinks).ideal(pl, panel_bias)
                reference = [value for vector in ideal for value in vector]
                for shift in (-40, 0, 40):
                    shifted = [tuple(ldexp(value, shift) for value in vector) for vector in pl]
                    choices = {}
                    for mode in (*MODES, "hinted_half"):
                        active = schedules[{"fixed": "bf16", "fixed_half": "float", "hinted_half": "float"}.get(mode, mode)]
                        fixed = schedules["fixed"] if mode in ("fixed", "fixed_half", "hinted_half") else None
                        storage = HALF if mode in ("fixed_half", "hinted_half") else BF16
                        source_values, undo = (pl, 0) if mode == "hinted_half" else (shifted, -shift)
                        try:
                            values, counts, _ = execute(source_values, active, fixed, storage)
                        except OverflowError:
                            choices[mode] = dict(overflow=True)
                            continue
                        returned = [float32(ldexp(value, undo) + b)
                                    for vector in values for value, b in zip(vector, panel_bias, strict=True)]
                        choices[mode] = dict(sse=squared_error(returned, reference), work=dict(counts))
                    records.append(dict(operator=row["operator"], tile=tile, panel=panel_index, shift=shift,
                                        reference_energy=squared(reference), choices=choices))
    return records


def study():
    checked = controls()
    ledger, _, parent = load()
    config_bytes = CONFIG.read_bytes()
    assert sha256(config_bytes).hexdigest() == ledger["checkpoint"]["config_sha256"]
    config = json.loads(config_bytes)
    assert not any(config["decoder_inject_noise"]) and config["timestep_conditioning"]
    controllers = observations()
    enc, nat = read_files(ARCHIVE), read_files(NATIVE)
    cases = []
    for row in ledger["operators"]:
        if row["layer"].endswith(".conv1.conv"):
            cases.extend(replay(row, controllers["spatial"], enc, nat))
    assert len(cases) == 105 and len({row["operator"] for row in cases}) == 20
    brief = {}
    for cut, schedules in controllers.items():
        brief[cut] = {mode: dict(states=len(c.table), expected=c.suffix(0, ()))
                      for mode, c in schedules.items() if isinstance(c, WidthController)}
    stress = stress_geometry(ledger, controllers["spatial"], enc, nat)
    assert len(stress) == 60
    service = price_completion(ledger, cases, controllers["spatial"])
    return dict(controls=checked, controller=brief, records=cases, learned_parent=parent,
                range_stress=stress, service=service)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = study()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))
    print("Verified 105 learned regions with causal, byte-safe inverse choices", flush=True)


if __name__ == "__main__":
    main()
