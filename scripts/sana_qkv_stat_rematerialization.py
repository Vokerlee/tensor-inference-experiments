"""Use mandatory LayerNorm statistics to reconstruct the QKV input from its live skip."""

import argparse
import gzip
from hashlib import sha256
import io
import json
from math import fsum, sqrt
from pathlib import Path
import struct
from zipfile import ZipFile

from residual_k_service_calendar import PRIORITIES, Shape
from residual_layer_placement import ARGUMENT_CAPACITY, BANK_WORD, RHS_BLOCK, groups
from sana_native_receiver import CAPTURE, NativeBridge, QUOTAS, phased_tail
from sana_ordered_consumer import CAPACITY, ConsumerCalendar, INPUT, REPORTS, TIMED
from sana_retained_qkv import TILE, projection_reservation, qkv_calendar, realize
from whole_receiver_data import npy


PARENT = REPORTS / "2026-12-20-sana-retained-qkv" / "result.json"
NATIVE = REPORTS / "2026-12-20-sana-native-receiver" / "result.json"
STATS_BYTES = 8
ARGUMENT_RATE = 256
SAMPLES = (0, 19, 37, 55)
ROUTES = ("repeat", "save_stats", "fused", "free_epilogue")


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bf16(value):
    word, = struct.unpack("<I", struct.pack("<f", value))
    rounded = (word + 0x7fff + ((word >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def array(archive, name, shape):
    header, data = npy(archive.read(name + ".npy"))
    assert header["descr"] == "<f4" and header["shape"] == shape
    assert all(not word & 65535 for (word,) in struct.iter_unpack("<I", data))
    return tuple(value for (value,) in struct.iter_unpack("<f", data))


def stats(row, eps):
    mean = f32(fsum(row) / len(row))
    variance = f32(fsum(f32(x - mean)**2 for x in row) / len(row))
    return mean, f32(1 / sqrt(f32(variance + eps)))


def normalized(row, summary, gain, bias):
    mean, inv = summary
    return tuple(bf16(bf16(bf16(f32(x - mean) * inv) * g) + b)
                 for x, g, b in zip(row, gain, bias, strict=True))


def exact_rows(shape):
    """Check that storing FP32 parameters reproduces one declared LayerNorm arithmetic."""
    source = json.loads(gzip.decompress((CAPTURE / "report.json.gz").read_bytes()))
    assert source["read_only_capture_matches_native_bytes"]
    header = json.loads((NATIVE.parent / "transformer-config.json").read_bytes())
    eps = header["norm_eps"]
    evidence = []
    for call_index in SAMPLES:
        call = source["calls"][call_index]
        blob = (CAPTURE / call["arrays"]).read_bytes()
        assert sha256(blob).hexdigest() == call["arrays_sha256"]
        with ZipFile(io.BytesIO(blob)) as archive:
            projection = array(archive, "native_projection_rows", (16, shape.n))
            skip = array(archive, "skip_rows", (16, shape.n))
            gate = array(archive, "gate", (1, shape.n))
        # Modulation values for the next block were not captured. Use a
        # fixed dyadic fixture to check both rounded pointwise operations.
        gain = tuple(1 + ((i % 7) - 3) / 32 for i in range(shape.n))
        bias = tuple(((i % 11) - 5) / 64 for i in range(shape.n))
        for index in (0, 7, 15):
            lane = slice(index * shape.n, (index + 1) * shape.n)
            row = tuple(bf16(bf16(z * g) + s)
                        for z, g, s in zip(projection[lane], gate, skip[lane], strict=True))
            mu, inv = stats(row, eps)
            expected = normalized(row, (mu, inv), gain, bias)
            saved = struct.unpack("<ff", struct.pack("<ff", mu, inv))
            for _ in range(5):
                recovered = normalized(row, saved, gain, bias)
                assert struct.pack(f"<{shape.n}f", *recovered) == struct.pack(f"<{shape.n}f", *expected)
            narrow = normalized(row, (bf16(mu), bf16(inv)), gain, bias)
            norm = fsum(x*x for x in expected)
            error = fsum((x-y)**2 for x, y in zip(expected, narrow, strict=True))
            evidence.append(dict(call=call_index, row=index, bytes_exact=True,
                                 bf16_parameter_relative=sqrt(error/norm),
                                 saved_fp32=struct.pack("<ff", *saved).hex()))
    return dict(epsilon=eps, definition="declared row reduction and BF16 affine rounding",
                modulation="fixed dyadic control", rows=evidence)


class StatBridge(NativeBridge):
    def __init__(self, shape, plan, calendar, retained, save_stats):
        super().__init__(shape, plan, calendar, eager=True)
        self.retained = retained
        self.save_stats = save_stats
        self.stat_ticks = 2 * shape.panels + 4

    def normalize(self, ready):
        if len(self.prepared) < self.retained:
            norm = self.cal.add("vector", 0, "layernorm_and_modulation", ready, ticks=self.norm_ticks)
            return self.cal.add("result", self.row_bytes, "retained_norm_store", norm)
        if not self.save_stats:
            return ready
        stats_job = self.cal.add("vector", 0, "layernorm_stats", ready, ticks=self.stat_ticks)
        return self.cal.add("result", STATS_BYTES, "normalization_state_store", stats_job)


def phase_inputs(cal, shape, retained, route):
    row_bytes = shape.panels * BANK_WORD

    def load(first, last, argument_release):
        cached = max(0, min(last, retained) - first)
        other = last - first - cached
        local = None
        dependent = None
        if cached:
            local = cal.add("result", cached * row_bytes, "retained_norm_load", argument_release)
        if other:
            raw = cal.add("dma", other * row_bytes, "raw_skip_reload_for_qkv", argument_release)
            params = None if route == "repeat" else cal.add(
                "result", other * STATS_BYTES, "normalization_state_load", argument_release)
            if route in ("repeat", "save_stats"):
                # Model the raw tile in argument storage, then read and
                # overwrite it through the same port. No duplicate tile.
                load_raw = cal.add("argument", other * row_bytes, "qkv_remat_read", raw, local)
                compute = (5 * shape.panels + 4) if route == "repeat" else 3 * shape.panels
                applied = cal.add("vector", 0, "qkv_remat_epilogue", load_raw, params, ticks=other * compute)
                dependent = cal.add("argument", other * row_bytes, "qkv_remat_write", applied)
            else:
                # The arrival stream feeds the vector pipeline before
                # placing reconstructed values in the argument store.
                compute = 0 if route == "free_epilogue" else other * 3 * shape.panels
                dependent = cal.add("vector", 0, "qkv_remat_fused", raw, params, ticks=compute)
        return local, dependent

    return load


def audit(cal, shape, comparison, retained, stored, width):
    assert all(cal.bytes[key] == value for key, value in comparison["bytes"].items())
    assert cal.bytes["bridge_raw_store"] == (
        0 if comparison["order"] == "panel_backing" else shape.output)
    external = shape.rows - retained
    reads = len(groups(3 * shape.panels, width))
    assert cal.bytes["raw_skip_reload_for_qkv"] == external * reads * shape.panels * BANK_WORD
    assert cal.bytes["normalization_state_store"] == (external * STATS_BYTES if stored else 0)
    assert cal.bytes["normalization_state_load"] == (external * STATS_BYTES * reads if stored else 0)
    assert cal.bytes["retained_norm_load"] == retained * reads * shape.panels * BANK_WORD
    assert cal.bytes["qkv_issue"] == shape.rows * 3 * shape.panels**2 * BANK_WORD
    assert cal.bytes["qkv_rhs"] == 3 * shape.panels**2 * RHS_BLOCK
    assert cal.bytes["qkv_program"] == len(groups(shape.rows, TILE)) * 3 * shape.panels**2 * RHS_BLOCK
    assert cal.bytes["qkv_store"] == 3 * shape.output


def candidate(shape, plan, comparison, profile, tail, quota, route, keep):
    cal = ConsumerCalendar(*(profile[key] for key in ("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick")),
                           quota)
    cal.rates["argument"] = ARGUMENT_RATE
    row_bytes = shape.panels * BANK_WORD
    width = tail["panel_group"]
    argument, downstream = projection_reservation(TILE, width, shape.panels)
    assert argument <= ARGUMENT_CAPACITY
    base = max(plan["result_bytes"] + quota * row_bytes, downstream)
    saved = route != "repeat"
    fields = STATS_BYTES if saved else 0
    available = CAPACITY - base - shape.rows * fields
    assert available >= 0
    retained = min(shape.rows, available // (row_bytes - fields)) if keep else 0
    total_result = base + retained * row_bytes + (shape.rows - retained) * fields
    assert total_result <= CAPACITY
    projection = StatBridge(shape, plan, cal, retained, saved)
    projection.build()
    phase = cal.join(*range(len(cal.tasks)))
    qkv_calendar(cal, shape, retained, phase, TILE, width,
                 input_loader=phase_inputs(cal, shape, retained, route))
    audit(cal, shape, comparison, retained, saved, width)
    fastest = min((cal.simulate(p) for p in PRIORITIES), key=lambda row: (row["finish"], row["policy"]))
    # The existing Q/K vector and DMA suffix remains identical.
    qk = tail["phases"]["qk_dma"] + tail["phases"]["qk_vector"]
    work = fastest["service_by_resource"]
    floor = max(work["dma"] + tail["phases"]["qk_dma"], work["matrix"], work["vector"])
    return dict(order=plan["order"], route=route, quota=quota, retained=retained, result_bytes=total_result,
                argument_bytes=argument, ticks=fastest["finish"] + qk, service_floor=floor,
                bytes=dict(cal.bytes), **fastest)


def run():
    parent = PARENT.read_bytes()
    legacy = json.loads(parent)
    old = NATIVE.read_bytes()
    native = json.loads(old)
    assert legacy["parent_sha256"] == sha256(old).hexdigest()
    original_bytes = TIMED.read_bytes()
    original = json.loads(original_bytes)
    assert native["calendar_sha256"] == sha256(original_bytes).hexdigest()
    source = json.loads(INPUT.read_bytes())
    control = next(row for row in source["results"]["sana"]
                   if row["core_vectors"] == TILE and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    assert (shape.rows, shape.n) == (native["geometry"]["rows"], native["geometry"]["width"])
    verification = exact_rows(shape)
    profiles = []
    for profile in original["results"]:
        static = next(r for r in legacy["profiles"] if r["ports"] == profile["ports"])
        tail = phased_tail(shape, native["geometry"], profile)
        by_order = {row["order"]: row for row in profile["comparison"]}
        winner = static["winner"]
        frozen_plan = next(plan for plan in original["plans"] if plan["order"] == winner["order"])
        replay = realize(shape, frozen_plan, by_order[winner["order"]], profile, tail,
                         winner["quota"], bool(winner["retained"]))
        assert replay["ticks"] == winner["ticks"]
        assert replay["result_bytes"] == winner["result_bytes"]
        assert replay["completions_sha256"] == winner["completions_sha256"]
        tested = [
            candidate(shape, plan, by_order[plan["order"]], profile, tail, quota, route, keep)
            for plan in original["plans"] for quota in QUOTAS for route in ROUTES for keep in (False, True)
        ]
        best = {route: min((item for item in tested if item["route"] == route),
                           key=lambda r: (r["ticks"], r["result_bytes"]))
                for route in ROUTES}
        profiles.append(dict(ports=profile["ports"], static=static["winner"], best=best, candidates=tested))
        print(profile["ports"], static["winner"]["ticks"],
              {key: (row["ticks"], row["result_bytes"]) for key, row in best.items()}, flush=True)
    return dict(status="complete", parent_sha256=sha256(parent).hexdigest(),
                verified=verification, shape=native["geometry"], profiles=profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = run()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
