"""Price checkpointing the FC1 input instead of the saved FC2 operand."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "reports" / "statistics"
RELEASE = STATS / "2026-12-18-shared-activation-hint-release" / "evidence.zip"
GRADIENT = STATS / "2026-12-18-shared-activation-late-gradient" / "evidence.zip"
PROTOCOL = ROOT / "data" / "learned-column-observer-20261216" / "protocol.json"
GEOMETRY = ROOT / "models" / "convnextv2-tiny" / "geometry-2026-11-23.json"
ROWS_PER_GROUP = 4
GROUPS = 12
PANEL = 128
LOCAL = 32
CONTEXT_ARGUMENTS = 2 * 1024**2
ISSUE_COSTS = (1, 4, 8)
PROGRAM_RATES = (256, 4096, 8192)


def ticks(amount, rate):
    return (amount + rate - 1) // rate


def archived(path):
    data = path.read_bytes()
    with ZipFile(path) as evidence:
        report = json.loads(gzip.decompress(evidence.read("report.json.gz")))
    return report, sha256(data).hexdigest()


def source_geometry():
    spec = json.loads(PROTOCOL.read_bytes())
    payload = (ROOT / spec["native_report"]).read_bytes()
    assert sha256(payload).hexdigest() == spec["native_report_sha256"]
    report = json.loads(gzip.decompress(payload))
    call, = report["calls"]
    assert call["arrays_sha256"] == spec["native_archive_sha256"]
    model = json.loads(GEOMETRY.read_bytes())

    def stage_layers(node):
        if isinstance(node, dict):
            if node.get("name") in {call["layer"], call["layer"][:-1] + "1"}:
                yield node
            for value in node.values():
                yield from stage_layers(value)
        elif isinstance(node, list):
            for value in node:
                yield from stage_layers(value)

    layers = {node["name"]: node for node in stage_layers(model)}
    fc1 = layers[call["layer"][:-1] + "1"]
    fc2 = layers[call["layer"]]
    spatial, width, output_cols = call["matrix_shape"]
    assert width == fc1["N"] == fc2["K"] and fc1["K"] == fc2["N"]
    assert output_cols == PANEL and report["native_repeat_matches_bytes"]
    return dict(layer=call["layer"], input_width=fc1["K"], hidden=width, spatial=spatial,
                sample_rows=spec["sample_rows"], dtype="native FP32 capture",
                report_sha256=sha256(payload).hexdigest(), timm=report["checkpoint"]["timm"])


def peak_bytes(mask, raw_bytes, checkpoint_bytes, summary_bytes, workspace):
    """Checkpoint input precedes the global GRN statistic and all FC2 outputs."""
    missing = GROUPS - mask.bit_count()
    live = missing * checkpoint_bytes + summary_bytes
    peak = live
    for i in range(GROUPS):
        peak = max(peak, live + raw_bytes)
        if mask & (1 << i):
            live += raw_bytes

    for i in range(GROUPS):
        if mask & (1 << i):
            live -= raw_bytes
        else:
            # Load the retained input into the argument arena before allocating
            # any raw replay destination in the activation arena.
            live -= checkpoint_bytes
            peak = max(peak, live + workspace)
    assert live == summary_bytes
    return peak


def placements(raw_bytes, checkpoint_bytes, summary_bytes, workspace, arena):
    candidates = []
    for mask in range(1 << GROUPS):
        peak = peak_bytes(mask, raw_bytes, checkpoint_bytes, summary_bytes, workspace)
        if peak <= arena:
            candidates.append((GROUPS - mask.bit_count(), peak, mask))
    return min(candidates) if candidates else None


def cost_model(geometry, raw, checkpoint, stats, missing, materialized, reference):
    width, hidden = geometry["input_width"], geometry["hidden"]
    rows = missing * ROWS_PER_GROUP
    k_tiles, n_tiles = ticks(width, PANEL), ticks(hidden, PANEL)
    fc1_issues = rows * k_tiles * n_tiles
    # Preferable FC1 weights-major grouping: one weight load/program per
    # K/N block over all missing rows. This assumes the rows can be batched.
    weight_tiles = k_tiles * n_tiles
    weight_bytes = weight_tiles * PANEL**2 * 2
    assert weight_bytes + rows * width * 4 <= CONTEXT_ARGUMENTS
    base_phase = GROUPS * ticks(raw, LOCAL)
    forward_port = base_phase + missing * ticks(checkpoint, LOCAL) + ticks(stats, LOCAL)
    backward_port = forward_port + (missing * ticks(raw, LOCAL) if materialized else 0)
    # A fused GELU pass followed by three unfused GRN passes is a declared
    # service model. Use zero vector and weight work for the serialized floor.
    vector = 4 * ticks(rows * hidden, PANEL)

    timing = []
    for issue in ISSUE_COSTS:
        matrix = fc1_issues * issue
        for program_rate in PROGRAM_RATES:
            programs = weight_tiles * ticks(PANEL**2 * 2, program_rate)
            timing.append(dict(
                issue=issue, program_rate=program_rate,
                serialized=forward_port + backward_port + matrix + vector + programs,
                phased_floor=forward_port + max(backward_port, matrix + programs, vector),
                serialized_zero_setup_and_vector=forward_port + backward_port + matrix,
                setup_budget_after_vector=reference - (forward_port + backward_port + matrix + vector),
            ))
    return dict(issues=fc1_issues, weight_tiles=weight_tiles, weight_bytes=weight_bytes,
                local_ticks=forward_port + backward_port, local_zero_summary_ticks=forward_port + backward_port
                - 2 * ticks(stats, LOCAL), vector_ticks=vector, timing=timing)


def run():
    release, release_hash = archived(RELEASE)
    gradient, gradient_hash = archived(GRADIENT)
    geometry = source_geometry()
    assert geometry["sample_rows"] == GROUPS * ROWS_PER_GROUP
    assert sorted(gradient["supports"][-1]) == list(range(GROUPS))
    raw = gradient["widths"]["8"]["raw_bytes"]
    assert raw == ROWS_PER_GROUP * geometry["hidden"] * 2
    assert release["fixed"]["frozen/streamed"]["feasible"] == release["fixed"]["coupled/streamed"]["feasible"]
    fixed = release["fixed"]["coupled/streamed"]["feasible"]
    arena = release["arena"]
    assert placements(raw, 0, 0, raw, arena) == tuple(
        release["exact"][key] for key in ("missing", "peak", "mask")
    )
    old_missing = release["exact"]["missing"]
    old_allowance = fixed["serial"] - release["exact"]["recompute_floor"]
    old_issues = old_missing * ROWS_PER_GROUP * ticks(geometry["input_width"], PANEL) * ticks(geometry["hidden"], PANEL)
    # Generous lower: one pass across all spatial rows even if every hidden
    # row already exists and there is no FC1 or square-root work to price.
    full_stat_floor = ticks(geometry["spatial"] * geometry["hidden"], PANEL)
    rows = []
    stats = geometry["hidden"] * 4
    for input_bits in (16, 32):
        checkpoint = ROWS_PER_GROUP * geometry["input_width"] * (input_bits // 8)
        for materialized in (False, True):
            workspace = raw if materialized else ROWS_PER_GROUP * PANEL * 2
            placement = placements(raw, checkpoint, stats, workspace, arena)
            missing, peak, mask = placement
            rows.append(dict(input_bits=input_bits, materialized=materialized, checkpoint_bytes=checkpoint,
                             summary_bytes=stats, workspace=workspace, missing=missing, peak=peak, mask=mask,
                             **cost_model(geometry, raw, checkpoint, stats, missing, materialized, fixed["serial"])))
    return dict(status="complete", sha256=dict(release=release_hash, gradient=gradient_hash,
                source=sha256(Path(__file__).read_bytes()).hexdigest()), geometry=geometry,
                old_allowance=old_allowance, old_issues=old_issues,
                full_stat_floor=full_stat_floor, arena=arena, fixed=fixed, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(output["geometry"], output["old_allowance"], output["old_issues"], output["full_stat_floor"])


if __name__ == "__main__":
    main()
