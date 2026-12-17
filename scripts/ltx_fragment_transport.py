"""Compare encoded LTX lowerings with weight prefetch and vector overlap."""

import argparse
from functools import lru_cache
import gzip
from itertools import product
import json
from math import ceil
from pathlib import Path

from fragment_transport import Cohort, Subgroup, assign, controls, interface_controls, schedule
from ltx_banked_lowering_schedule import LHS_BYTES, MODES, OPERAND_BYTES, RHS_BYTES, load
from ltx_inverse_capacity_replay import anchors, feeder
from ltx_resident_context_replay import PARENT, RASTER, ROOT, VEC, parent, spatial_steps


RESIDENT = ROOT / "reports/statistics/2026-12-17-ltx-resident-context"
OPTIONS = (
    ("serial", 0, 1, ""),
    ("split0", 0, 1, ""),
    ("split4", 4, 1, ""),
    ("split16", 16, 1, ""),
    ("split16-q2", 16, 2, ""),
    ("shared4", 16, 2, "WWWWR"),
    ("shared8", 16, 2, "WWWWWWWWR"),
)
LOAD_TICKS = ceil(RHS_BYTES / 4096)
EXCHANGE_BUFFERS = (16384, 16896, 17408)


@lru_cache(maxsize=32)
def trace(mode, channels, panels, mask, shared, group, vector_ops):
    direct = mode == MODES[0]
    planes = (0,) if direct else RASTER
    plan = feeder(mode, channels, mask, planes, shared)
    if plan is None:
        return None
    phases = spatial_steps()
    keys = {plane: sorted(weight for weight in plan["requests"] if weight[0] == plane)
            for plane in planes}
    refs = {weight: sorted(reqs) for weight, reqs in plan["requests"].items()}
    cohorts = []
    for panel, start in product(range(panels), range(0, 8, group)):
        end = min(start + group, 8)
        subgroups = []
        for plane in planes:
            if direct:
                operations = tuple(((panel, weight), ready) for weight in keys[plane]
                                   for tile, _, ready in refs[weight] if start <= tile < end)
                subgroups.append(Subgroup(operations, 0))
            else:
                work = phases[plane]["adds"] + phases[plane]["moves"]
                for chosen_tile in range(start, end):
                    operations = tuple(((panel, weight), ready) for weight in keys[plane]
                                       for tile, _, ready in refs[weight] if tile == chosen_tile)
                    subgroups.append(Subgroup(operations, ceil(work / vector_ops)))
        cohorts.append(Cohort(tuple(subgroups), 4 * (end - start) * 4))
    slots = (OPERAND_BYTES - plan["lhs_packets"] * LHS_BYTES) // RHS_BYTES
    width = max(max(row["before"], row["inside"], row["after"]) for row in phases.values())
    assert slots >= 1 and width == 4
    return tuple(cohorts), slots


def run_options(compiled, matrix_ticks, group, direct):
    measured = {}
    for name, depth, credits, calendar in OPTIONS:
        if direct and name == "split16-q2":
            continue
        row = schedule(compiled, matrix_ticks, LOAD_TICKS, depth, credits, calendar, serial=name == "serial")
        row["capacity"] = VEC * (4 * group + (0 if direct else credits))
        measured[name] = row
    assert (measured["split16"]["last"] <= measured["split4"]["last"] <=
            measured["split0"]["last"] <= measured["serial"]["last"])
    if not direct:
        assert measured["split16-q2"]["last"] <= measured["split16"]["last"]
    assert len({r["rhs_loads"] for r in measured.values()}) == 1
    return measured


def compare(ledger):
    inverse, inverse_digest = parent(PARENT, "schedule.json.gz")
    previous, receipt = parent(RESIDENT, "report.json.gz")
    baseline = {(row["operator"], row["region"], row["shared_ports"], row["matrix_ticks"], row["vector_ops"]): row
                for row in inverse["capacity"]["profiles"]}
    wide = {(row["operator"], row["region"], row["shared"], row["matrix_ticks"], row["vector_ops"]): row
            for row in previous["hardware"]["profiles"]}
    precision = {(row["operator"], row["region"]): row for row in inverse["precision"]["records"]}
    records = []
    checks = 0
    for operator, region, channels, panels, mask in anchors(ledger):
        for shared, matrix_ticks, vector_ops in product((False, True), (1, 4), (1, 4)):
            key = operator, region, shared, matrix_ticks, vector_ops
            references = baseline[key]["records"]["im2col"]
            resident = wide[key]["rows"]
            shape = dict(operator=operator, region=region, channels=channels, panels=panels,
                         shared_ports=shared, matrix_ticks=matrix_ticks, vector_ops=vector_ops)
            rows = []
            for mode, group in product(MODES, (4, 8)):
                compiled_trace = trace(mode, channels, panels, mask, shared, group, vector_ops)
                if compiled_trace is None:
                    continue
                cohorts, slots = compiled_trace
                direct = mode == MODES[0]
                for limit in (8, "default"):
                    allowed = slots if limit == "default" else min(limit, slots)
                    compiled = assign(cohorts, allowed)
                    measured = run_options(compiled, matrix_ticks, group, direct)
                    if limit == "default":
                        expected = references[str(group)] if direct else next(
                            row for row in resident if not row["private"] and row["group"] == group
                            and row["scratch"] == 1 and row["rhs_bound"] == 128)
                        assert measured["serial"]["last"] == expected["last_spatial" if direct else "time"], (
                            shape, mode, group, measured["serial"]["last"], expected)
                        assert measured["serial"]["rhs_loads"] == expected["rhs_loads"]
                        checks += 1
                    rows.append(dict(mode=mode, group=group, limit=limit, slots=allowed, options=measured))
            quality = precision[operator, region]
            outcomes = {}
            for capacity, cut, limit, transport in product(EXCHANGE_BUFFERS, ("spatial", "contrast"),
                                                          (8, "default"), ("serial", "split", "shared4", "shared8")):
                options = ("split0", "split4", "split16", "split16-q2") if transport == "split" else (transport,)
                best = {}
                for mode, numerics in zip(MODES, ("direct", "spatial32"), strict=True):
                    if quality["errors"][numerics][cut] * 128**2 > quality["reference"][cut]:
                        continue
                    legal = [(row["options"][name]["last"], row["group"], name)
                             for row in rows if row["mode"] == mode and row["limit"] == limit
                             for name in options if name in row["options"]
                             and row["options"][name]["capacity"] <= capacity]
                    if legal:
                        best[mode] = min(legal)
                outcomes[f"{capacity}/{cut}/{limit}/{transport}"] = best
            records.append(dict(**shape, rows=rows, outcomes=outcomes))
    assert len(records) == 120 and checks > 0
    return dict(inverse=inverse_digest, resident=receipt, checks=checks, profiles=records)


def gemm():
    """Replay the inherited 48x768x128 projection with a fixed dense order."""
    rows = []
    for slots, group in product((1, 2, 3), (1, 8)):
        cohorts = tuple(Cohort((Subgroup(tuple((key, 0) for key in range(3) for _ in range(group)), 0),),
                               group * 4) for _ in range(48 // group))
        compiled = assign(cohorts, slots)
        options = {name: schedule(compiled, 4, LOAD_TICKS, depth, 1, calendar, serial=name == "serial")
                   for name, depth, _, calendar in OPTIONS if name != "split16-q2"}
        assert all(row["matrix_issues"] == 144 for row in options.values())
        rows.append(dict(rhs_slots=slots, group=group, options=options))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checks = controls()
    ledger, _, _ = load()
    report = dict(controls=checks, interface=interface_controls(), convolution=compare(ledger), gemm=gemm())
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(gzip.compress(
        json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(f"Verified {checks} transport controls and {report['convolution']['checks']} serial schedule readbacks.")


if __name__ == "__main__":
    main()
