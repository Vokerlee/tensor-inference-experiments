"""Price inverse precision and fallback using a stored FP32-plane shadow."""

import gzip
from hashlib import sha256
from itertools import product
import json
from math import ceil
from pathlib import Path
from zipfile import ZipFile

from ltx_inverse_capacity_replay import anchors, matrix_phases
from ltx_banked_lowering_schedule import MODES, RHS_BYTES


ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/statistics/2026-12-17-ltx-inverse-state-schedule"


def source():
    manifest = json.loads((PARENT / "index.json").read_bytes())
    payload = (PARENT / "evidence.zip").read_bytes()
    digest = sha256(payload).hexdigest()
    assert any(item["archive"] == "evidence.zip" and item["sha256"] == digest
               for item in manifest["files"])
    with ZipFile(PARENT / "evidence.zip") as archive:
        data = json.loads(gzip.decompress(archive.read("schedule.json.gz")))
    return data["capacity"], digest


def replay_phases(phases, measured, actions, vector_rate, shadow_rate=None, range_rate=1,
                  observers=False, reductions=False):
    """Serialize observer and copy work against the existing phase barriers."""
    tick = 0
    for panel, (tiles, steps) in enumerate(phases):
        assert tiles == 8
        for plane, (earliest, delta) in zip(actions, steps, strict=True):
            tick = max(tick + delta, earliest)
            stats = measured.get(panel, {}).get(plane, {})
            tick += ceil((tiles * actions[plane] + stats.get("conversions", 0)) / vector_rate)
            if observers:
                ranges = stats.get("ranges", 0) + stats.get("extra_ranges", 0)
                decodes = stats.get("decisions", 0)
                residual = stats.get("conversions", 0) if reductions else 0
                # One vector-peak estimate costs one observation. The residual
                # method pays a difference, a square, and a reduction per vector.
                tick += ceil((ranges + decodes + 3*residual) / range_rate)
            if shadow_rate is not None:
                tick += ceil(tiles * 512 / shadow_rate)
        tick += 4 * 4 * tiles
    return tick


def compute(ledger, evidence, schedules):
    capacity, parent_sha = source()
    rows = {(row["operator"], row["region"]): row for row in evidence}
    shapes = {(op, region): (channels, panels, mask) for op, region, channels, panels, mask in anchors(ledger)}
    records = []
    order = schedules["fixed"]["order"]
    nodes = schedules["bf16"].nodes
    milestones = schedules["fixed"]["program"]["milestones"]
    actions = {step["leaf"]: len(step["operations"]) for step in milestones}
    assert len(nodes) == sum(actions.values()) == 32
    wide_names = ("planes32", "vertical_columns32", "vertical_best32", "horizontal_raster32", "spatial_raster32")
    for profile in capacity["profiles"]:
        key = profile["operator"], profile["region"]
        if key not in rows:
            continue
        row = rows[key]
        channels, panels, mask = shapes[key]
        ticks, rate = profile["matrix_ticks"], profile["vector_ops"]
        wide_options = [
            (timing["last_spatial"], mode, timing["rhs_loads"])
            for mode in wide_names for timing in profile["records"][mode].values()
            if timing is not None and timing["reserved_result"] <= 16384
        ]
        if not wide_options:
            continue
        wide, wide_mode, wide_loads = min(wide_options)
        trace = matrix_phases(MODES[1], channels, panels, mask, order, profile["shared_ports"], 8, ticks)
        if trace is None:
            continue
        phases, loads, issues, _, _, _ = trace
        baseline = profile["records"]["spatial_mixed_state"]["8"]
        fixed_time = replay_phases(phases, row["phases"]["fixed"], actions, rate)
        assert fixed_time == baseline["last_spatial"] and loads == baseline["rhs_loads"]
        panels_per_region = 8 * panels
        shadow = row["shadow_bytes"]
        assert shadow == panels_per_region * 16 * 512
        cuts = []
        for mode, bound, tolerance, bandwidth, observe in product(
            ("fixed", "fixed_half", "float", "hybrid", "hybrid_int"),
            ("peak", "whole", "segments"), (128, 256, 512), (128, 1024, 4096), (1, 4)
        ):
            cut = (row["certificate"][mode]["bound"] if bound == "peak"
                   else row["energy_certificates"][bound][mode])["norm2"]
            rejected = cut is None or cut * tolerance > 1
            base = replay_phases(phases, row["phases"][mode], actions, rate, bandwidth, observe, True, bound != "peak")
            # Obtain one scalar RMS/radius comparison per output site. The
            # squared norm can be shared with the eventual native continuation.
            guarded = base + ceil(32 / observe)
            extra_return = 4 * 4 * panels_per_region
            recovery = (ceil(shadow / bandwidth) + ceil(24 * panels_per_region / rate) + extra_return) if rejected else 0
            cuts.append(dict(mode=mode, bound=bound, inverse_budget=tolerance, shadow_rate=bandwidth,
                             observer_rate=observe, rejected=rejected, shadow_write=shadow,
                             shadow_read=shadow if rejected else 0, recovery_ticks=recovery,
                             end=guarded + recovery))
        records.append(dict(operator=key[0], region=key[1], shared=profile["shared_ports"],
                            matrix_ticks=ticks, vector_ops=rate, static=fixed_time,
                            candidates=cuts, full_fp32=wide, full_fp32_mode=wide_mode,
                            full_fp32_rhs_loads=wide_loads, compact_rhs_loads=loads, rhs_bytes=RHS_BYTES*loads,
                            compact_matrix_issues=issues))
    assert records
    return dict(profiles=records, parent=parent_sha)
