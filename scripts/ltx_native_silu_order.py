"""Hold out native LTX receiver states when testing the frozen suffix rule."""

import argparse
from hashlib import sha256
import json
from itertools import product
from pathlib import Path
import struct
from urllib.request import urlopen

import numpy as np

from array_evidence_audit import round_bf16
from ltx_silu_order_format import (
    LEVELS, PANEL, RAW, SLOPE_DENOMINATOR, TOLERANCE, Panel, advance, carrier, exact_exponent, finish, port_bytes, select,
)
from ltx_silu_retention import PROTOCOL as FIXTURE_PROTOCOL
from sana_prefix_source import read_range


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/ltx-native-silu-order-20261220/protocol.json"
CAPTURE = ROOT / "reports/statistics/2026-12-02-ltx-native-convolution-captures"
FILENAME = "vae/diffusion_pytorch_model.safetensors"
CHANNELS = 8 * PANEL


def checkpoint_slices(checkpoint, limit):
    repo, rev = checkpoint["repository"], checkpoint["revision"]
    host = f"https://huggingface.co/{repo}"
    with urlopen(f"https://huggingface.co/api/models/{repo}/tree/{rev}/vae", timeout=30) as response:
        metadata = response.read(65537)
    assert len(metadata) <= 65536
    entry = next(item for item in json.loads(metadata) if item["path"] == FILENAME)
    assert entry["lfs"]["oid"] == checkpoint["weight_sha256"]
    url = f"{host}/resolve/{rev}/{FILENAME}"
    size = int(entry["size"])

    def acquire(start, length, maximum):
        return read_range(url + f"?bounded_offset={start}", start, start + length - 1,
                          maximum=maximum, total_bytes=size)

    length = struct.unpack("<Q", acquire(0, 8, 8))[0]
    header = acquire(8, length, 1024**2)
    entries = json.loads(header)
    records = []

    def load(name, shape, rows=None, *, first_row=0):
        info = entries[name]
        assert info["shape"] == list(shape)
        dtype = {"BF16": "<u2", "F32": "<f4", "F16": "<f2"}[info["dtype"]]
        step = np.dtype(dtype).itemsize
        lower, upper = info["data_offsets"]
        assert upper - lower == int(np.prod(shape)) * step
        count_rows = shape[0] if rows is None else rows
        assert first_row >= 0 and count_rows > 0 and first_row + count_rows <= shape[0]
        selected = (count_rows, *shape[1:])
        count = int(np.prod(selected)) * step
        assert sum(r["bytes"] for r in records) + count <= limit
        start = 8 + length + lower + first_row * (upper - lower) // shape[0]
        data = acquire(start, count, limit)
        records.append(dict(name=name, slice=[start, start + count - 1], bytes=count, sha256=sha256(data).hexdigest()))
        array = np.frombuffer(data, dtype=dtype).reshape(selected)
        if dtype == "<u2":
            array = (array.astype(np.uint32) << 16).view(np.float32)
        return round_bf16(array.astype(np.float32))

    return load, dict(repository=repo, revision=rev, lfs_oid=entry["lfs"]["oid"],
                      header_sha256=sha256(header).hexdigest(), ranges=records)


def modulation_from_slices(load, blocks):
    emb = "decoder.mid_block.time_embedder.timestep_embedder."
    width = 4 * CHANNELS
    amp = 2 * CHANNELS
    w1 = load(emb + "linear_1.weight", (width, 256))
    b1 = load(emb + "linear_1.bias", (width,))
    hidden = round_bf16(w1[:, :128].astype(np.float64).sum(axis=1) + b1)
    hidden = round_bf16(silu(hidden))
    w2 = load(emb + "linear_2.weight", (width, width), rows=amp)
    b2 = load(emb + "linear_2.bias", (width,), rows=amp)
    time = round_bf16(w2.astype(np.float64) @ hidden.astype(np.float64) + b2)
    modulation = {}
    for block in blocks:
        table = load(f"decoder.mid_block.resnets.{block}.scale_shift_table", (4, CHANNELS), rows=2)
        shift, scale = round_bf16(time.reshape(2, CHANNELS) + table)
        modulation[block] = (round_bf16(1 + scale), shift)
    return modulation


def load_modulation(checkpoint, blocks, limit):
    load, source = checkpoint_slices(checkpoint, limit)
    return modulation_from_slices(load, blocks), source


def silu(x):
    x = x.astype(np.float64)
    return x / (1 + np.exp(-x))


def load_calls(resolution, calls):
    result = {}
    digests = {}
    directory = CAPTURE / f"ltx-bitchecked-native{resolution}-20261202"
    for call in calls:
        path = directory / f"call{call:03d}.npz"
        digests[path.name] = sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as archive:
            native = archive["native_regions"]
            positions = archive["positions"]
            # The center of a 3^3 stencil is the unpadded receiver output.
            after = archive["patches"][:, :, 1:-1, 1:-1, 1:-1]
        assert native.shape[0:1] + native.shape[2:] == after.shape[0:1] + after.shape[2:]
        assert native.shape[1] == CHANNELS
        vectors = np.moveaxis(native, 1, -1).reshape(len(positions), -1, CHANNELS)
        source = np.moveaxis(after, 1, -1).reshape(len(positions), -1, after.shape[1])
        result[call] = positions, vectors, source
    return result, digests


def bf16_receiver(x, inverse_rms, gain, shift):
    normed = round_bf16(x * inverse_rms)
    return round_bf16(silu(round_bf16(round_bf16(normed * gain) + shift)))


def panel_pack(row, gain, shift, inverse_rms, real, grid_bits):
    panels, reconstructions = [], []
    grid = 1 << grid_bits
    energy = 0.0
    for start in range(0, CHANNELS - PANEL, PANEL):
        x = row[start:start + PANEL].astype(np.float64)
        g = gain[start:start + PANEL].astype(np.float64)
        b = shift[start:start + PANEL].astype(np.float64)
        safe_segment = [int(float(v) * grid) for v in x]
        assert all(v / grid == a for v, a in zip(safe_segment, x, strict=True))
        energy += float(x @ x)
        prefix_inverse = 1 / np.sqrt(energy / CHANNELS + 1e-8)
        narrow = [np.array([v / grid for v in carrier(safe_segment, levels, grid)[2]]) for levels in LEVELS]
        loss, actual = [], []
        for q in reversed(narrow):
            upper = b + np.maximum(0, np.maximum(x*g, q*g)) * prefix_inverse
            slopes = np.select((upper <= 0, upper <= 0.5, upper <= 1), (14, 21, 28), default=32)
            charge = (slopes * (q-x) * g * prefix_inverse)**2
            loss.append(float(np.sum(charge) / CHANNELS))
            delta = real[start:start + PANEL] - silu(q * inverse_rms * g + b)
            actual.append(float(delta @ delta))
        panels.append(Panel((RAW, exact_exponent(safe_segment, grid_bits), PANEL+1, PANEL//2+1),
                            1, ((0, 0, *loss),), ((0.0, 0.0, *actual),)))
        reconstructions.append((x, x, *reversed(narrow)))
    return panels, reconstructions


def rms(x, y):
    return float(np.sqrt(np.mean((x.astype(np.float64) - y)**2)))


MASKS = np.array(list(product(range(4), repeat=7)), dtype=np.int8)


def fixed_lifetimes(panels, profile, *, return_peak=False):
    """Vectorize the shared advance/finish calendar over all compile-time masks."""
    alignment, gap, lanes, capacity = profile
    ports = np.array([[port_bytes(panel, mode, alignment) for mode in range(4)] for panel in panels])
    sizes = ports[np.arange(7), MASKS]
    alias = (MASKS == 0) | ((MASKS == 1) & (sizes == RAW))
    encode = (2 * PANEL + lanes - 1) // lanes
    decode = (PANEL + lanes - 1) // lanes
    clocks, changes = [], []
    tail = np.zeros(len(MASKS), dtype=np.int32)
    for position in range(7):
        start = np.maximum(tail, position * gap)
        tail = start + encode * ~alias[:, position] + sizes[:, position] // alignment
        clocks.extend((np.full_like(tail, position * gap), start, tail))
        changes.extend((np.full_like(tail, RAW), sizes[:, position] * ~alias[:, position],
                        -RAW * ~alias[:, position]))
    clocks.append(np.full_like(tail, 7 * gap))
    changes.append(np.full_like(tail, RAW))
    events = np.stack(changes, axis=1)
    order = np.argsort(1024 * np.stack(clocks, axis=1) + events, axis=1)
    peak = np.cumsum(np.take_along_axis(events, order, axis=1), axis=1).max(axis=1)
    ticks = (np.maximum(tail, 7 * gap) + (sizes // alignment + decode * ~alias).sum(axis=1)
             + RAW // alignment + (8 * PANEL * 3 + lanes - 1) // lanes)
    for mode in range(4):
        index = mode * ((4**7 - 1) // 3)
        calendar = (0, 0, 0, (), ())
        for panel in panels:
            calendar = advance(calendar, panel, mode, profile, 0)
        checked = finish(calendar, profile)
        assert bool(peak[index] <= capacity) == bool(checked)
        if checked:
            assert checked["ticks"] == ticks[index] and checked["peak"] == peak[index]
    return (peak if return_peak else peak <= capacity), ticks


def fixed_case(panels, reconstructions, row, native, inverse, gain, shift, profile):
    """Give static masks zero observation work and score native BF16 error."""
    feasible, ticks = fixed_lifetimes(panels, profile)
    errors = []
    for i, options in enumerate(reconstructions):
        span = slice(i * PANEL, (i + 1) * PANEL)
        errors.append([rms(bf16_receiver(q, inverse, gain[span], shift[span]), native[span])**2
                       for q in options])
    last = slice(7 * PANEL, 8 * PANEL)
    # The final raw panel's finite replay discrepancy is common to all masks.
    common = rms(bf16_receiver(row[last], inverse, gain[last], shift[last]), native[last])
    error_sq = (np.array(errors)[np.arange(7), MASKS].sum(axis=1) + common**2) / 8
    return feasible & (error_sq <= 1 / TOLERANCE**2), ticks


def best_fixed(good, clocks):
    served = np.sum(good, axis=0)
    paid = np.sum(np.where(good, clocks, 0), axis=0)
    winner = int(np.lexsort((np.arange(len(MASKS)), paid, -served))[0])
    count = int(served[winner])
    return dict(index=winner, rows=count, mean_ticks=float(paid[winner] / count) if count else None,
                mask=MASKS[winner].tolist())


def replay(row, native, gain, shift, profiles, grid_bits):
    inverse = 1 / np.sqrt(np.mean(row.astype(np.float64)**2) + 1e-8)
    finite = bf16_receiver(row, inverse, gain, shift)
    real = silu(row.astype(np.float64) * inverse * gain + shift)
    panels, reconstructions = panel_pack(row, gain, shift, inverse, real, grid_bits)
    summary = []
    for profile in profiles:
        result = {policy: select(panels, profile, 1, policy, exhaustive=policy == "exact")
                  for policy in ("raw", "exact", "shared", "shared_reserve", "shared_costly")}
        for chosen in (x for x in result.values() if x is not None):
            rebuilt = np.concatenate([*(r[i] for r, i in zip(reconstructions, chosen["mask"], strict=True)),
                                      row[-PANEL:]])
            received = bf16_receiver(rebuilt, inverse, gain, shift)
            chosen["bf16_rms"] = rms(received, finite)
            chosen["native_rms"] = rms(received, native)
        summary.append(result)
    detail = dict(reference_rms=rms(finite, native), exact_words=int(np.count_nonzero(finite == native)),
                  real_reference_rms=rms(real, native), profiles=summary)
    return detail, fixed_case(panels, reconstructions, row, native, inverse, gain, shift, profiles[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol_bytes = PROTOCOL.read_bytes()
    protocol = json.loads(protocol_bytes)
    inputs = json.loads((CAPTURE / "owned-parent/report.json").read_bytes())
    assert inputs["settings"]["decoder_timestep"] == 0
    assert TOLERANCE * protocol["max_candidate_rms"] == 1 and SLOPE_DENOMINATOR == 28
    grid_bits = json.loads(FIXTURE_PROTOCOL.read_bytes())["grid_bits"]
    cuts = protocol["calls"]
    assert inputs["calls"][0]["layer"] == "conv_in.conv"
    assert inputs["calls"][2]["layer"] == "mid_block.resnets.0.conv2.conv"
    for cut in cuts:
        assert inputs["calls"][cut["receiver"]]["layer"] == f'mid_block.resnets.{cut["block"]}.conv1.conv'
    modulation, source = load_modulation(inputs["checkpoint"], [c["block"] for c in cuts],
                                         protocol["maximum_checkpoint_payload_bytes"])
    results = []
    archives = {}
    by_cut = {}
    for resolution in (128, 256):
        data, archives[resolution] = load_calls(resolution, sorted({i for c in cuts for i in (*c["sources"], c["receiver"])}))
        for cut in cuts:
            positions, _, after = data[cut["receiver"]]
            assert all(np.array_equal(positions, data[i][0]) for i in cut["sources"])
            first, *rest = [data[i][1] for i in cut["sources"]]
            before = first if not rest else round_bf16(first + rest[0])
            gain, shift = modulation[cut["block"]]
            rows, fixed = zip(*(replay(x, y, gain, shift, protocol["profiles"], grid_bits)
                                for x, y in zip(before.reshape(-1, CHANNELS), after.reshape(-1, CHANNELS), strict=True)),
                              strict=True)
            good, clocks = (np.stack(m) for m in zip(*fixed, strict=True))
            optimum = best_fixed(good, clocks)
            transferred = None
            if resolution == 128:
                by_cut[cut["name"]] = optimum["index"]
            else:
                index = by_cut[cut["name"]]
                ok = good[:, index]
                transferred = dict(mask=MASKS[index].tolist(), rows=int(ok.sum()),
                                   mean_ticks=float(clocks[ok, index].mean()) if ok.any() else None)
            score = max(r["reference_rms"] for r in rows)
            print(resolution, cut["name"], len(rows), score, flush=True)
            results.append(dict(resolution=resolution, cut=cut["name"], rows=rows, fixed_oracle=optimum,
                                fixed_from_128=transferred, valid_native_reference=score <= protocol["max_native_receiver_rms"]))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(protocol=sha256(protocol_bytes).hexdigest(), source=source,
                                           archives=archives, results=results), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
