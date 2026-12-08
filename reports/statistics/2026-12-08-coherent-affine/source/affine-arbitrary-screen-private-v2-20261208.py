"""PRIVATE exhaustive scalar-scale oracle; never a proposed runtime controller."""

import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import torch
from array_evidence_audit import digest
from coherent_affine_pair import quantize
from complex_winograd import ORBITS, scheme
from frozen_spatial_inputs import operators
from probe_coherent_affine_ranges import screen, row_sse

root = Path.cwd()
parent = root / "results/coherent-affine-source-screen-20261208/report.json"
old = json.loads(parent.read_text())
work_parent = json.loads((root / old["parent_report"]).read_text())
work = root / work_parent["work_report"]
assert digest(work) == work_parent["work_report_sha256"]
torch.set_num_threads(2)
rr, vv = np.meshgrid(np.arange(-127, 128), np.arange(-127, 128), indexing="ij")
rr = rr.ravel().astype(np.float64)
vv = vv.ravel().astype(np.float64)
forms = (rr, vv, rr + vv)
l0 = (rr != 0).astype(np.int32) + (vv != 0)


def clip_constraint(lower, upper, minimum, maximum, center, guard):
    # minimum*t >= center-guard; maximum*t <= center+guard.
    if minimum > 0:
        np.maximum(lower, (center - guard) / minimum, out=lower)
    elif minimum < 0:
        np.minimum(upper, (center - guard) / minimum, out=upper)
    else:
        upper[center > guard] = -1
    if maximum > 0:
        np.minimum(upper, (center + guard) / maximum, out=upper)
    elif maximum < 0:
        np.maximum(lower, (center + guard) / maximum, out=lower)
    else:
        upper[center < -guard] = -1


def oracle(summary, rule=None, guard=126):
    if max(abs(x) for x in summary.values()) == 0:
        return 1.0, (0, 0)
    lower = np.zeros(len(rr))
    upper = np.full(len(rr), np.inf)
    for prefix, center in zip(("r", "v", "z"), forms, strict=True):
        clip_constraint(
            lower,
            upper,
            summary[prefix + "_min"],
            summary[prefix + "_max"],
            center,
            guard,
        )
    if rule is not None:
        for value, center in zip(rule, (rr, vv), strict=True):
            # RNE(value/step) with clamped center: boundary cells extend to infinity.
            low = center - 0.5
            high = center + 0.5
            low[center == -127] = -np.inf
            high[center == 127] = np.inf
            if value > 0:
                np.maximum(lower, low / value, out=lower)
                np.minimum(upper, high / value, out=upper)
            elif value < 0:
                np.maximum(lower, high / value, out=lower)
                np.minimum(upper, low / value, out=upper)
            else:
                upper[center != 0] = -1
    upper[(upper < lower) | (upper <= 0)] = -1
    best = upper.max()
    assert np.isfinite(best) and best > 0
    indices = np.flatnonzero(upper == best)
    selected = min(
        indices, key=lambda i: (int(l0[i]), abs(rr[i]) + abs(vv[i]), rr[i], vv[i])
    )
    # Strictly inside the feasible endpoint, not parity-ambiguous half ties.
    step = np.nextafter(np.float32(1 / best), np.float32(np.inf))
    return float(step), (int(rr[selected]), -int(vv[selected]))


# Independent small known geometries before observed data.
assert oracle(dict(r_min=0, r_max=8, v_min=0, v_max=8, z_min=0, z_max=8))[0] < 8 / 126
assert (
    oracle(dict(r_min=-8, r_max=8, v_min=-8, v_max=8, z_min=-16, z_max=16))[0]
    >= 16 / 126
)
out = root / "results/coherent-affine-arbitrary-private-20261208"
out.mkdir(exist_ok=False)
result = dict(
    status="running",
    experiments_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip(),
    prototype_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    parent_report=str(parent.relative_to(root)),
    parent_sha256=digest(parent),
    operators=[],
    limitations=[
        "PRIVATE exhaustive 65025 integer-center pairs per row: numerical opportunity oracle, explicitly NOT a realizable cheap runtime controller.",
        "Same deterministic12 frozen operators, no receiving/reference products, modified full forward, task fidelity, timing or energy.",
        "Arbitrary FP32 scale chosen inside each continuous feasible endpoint; midpoint/mean tie boundaries approached from within. No clipping/data-dependent retries in quantization.",
        "Coded-weight correction and metadata not executed/charged here; source SSE only. Fixed INT8 width does not save bytes. No new models or tensor archives.",
    ],
)
seen = set()
for identity, data, weight, _ in operators(root, work):
    key = (identity["capture"], data["patches"].shape[1], len(weight))
    if key in seen:
        continue
    seen.add(key)
    if len(result["operators"]) == 12:
        break
    old_record = old["operators"][len(result["operators"])]
    assert (
        identity["source_arrays_sha256"] == old_record["source_arrays_sha256"]
        and identity["layer"] == old_record["layer"]
    )
    maps = scheme()
    values = (
        (
            maps.input
            @ torch.from_numpy(data["patches"]).to(torch.complex64)
            @ maps.input.t()
        )
        .permute(2, 3, 0, 1)
        .contiguous()
        .numpy()
    )
    groups = []
    for previous in old_record["groups"]:
        i, j = previous["orbit"]
        start = previous["channel_start"]
        source = values[i, j, :, start : start + 256]
        group = dict(channel_start=start, orbit=[i, j], cases={})
        means = np.stack(
            (
                source.real.astype(np.float64).mean(axis=-1),
                -source.imag.astype(np.float64).mean(axis=-1),
            ),
            axis=-1,
        )
        for method in ("zero", "midpoint", "mean", "joint"):
            plans = []
            for index, summary in enumerate(previous["ranges"]):
                if method == "zero":
                    maximum = max(abs(v) for v in summary.values())
                    step = float(
                        np.nextafter(
                            np.float32(maximum / 126 if maximum else 1),
                            np.float32(np.inf),
                        )
                    )
                    plans.append((step, (0, 0)))
                else:
                    rule = (
                        None
                        if method == "joint"
                        else means[index]
                        if method == "mean"
                        else (
                            (summary["r_min"] + summary["r_max"]) / 2,
                            (summary["v_min"] + summary["v_max"]) / 2,
                        )
                    )
                    plans.append(oracle(summary, rule))
            steps = np.asarray([p[0] for p in plans], np.float32)
            centers = np.asarray([p[1] for p in plans], np.int8)
            codes = quantize(source, steps, centers, -1)
            group["cases"][method] = dict(
                steps=steps.tolist(),
                centers=centers.tolist(),
                source_sse=row_sse(source, codes, steps, centers).tolist(),
                live_form_rows=sum(
                    int(np.count_nonzero(np.any(c != 0, axis=-1))) for c in codes
                ),
                nonzero_centers=int(np.count_nonzero(centers)),
            )
        groups.append(group)
    result["operators"].append(dict(**identity, groups=groups))
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print("ARBITRARY_ORACLE", len(result["operators"]), identity["layer"], flush=True)
result["status"] = "complete"
result["summary"] = {
    m: dict(
        source_sse=sum(
            sum(g["cases"][m]["source_sse"])
            for o in result["operators"]
            for g in o["groups"]
        ),
        live_form_rows=sum(
            g["cases"][m]["live_form_rows"]
            for o in result["operators"]
            for g in o["groups"]
        ),
        nonzero_centers=sum(
            g["cases"][m]["nonzero_centers"]
            for o in result["operators"]
            for g in o["groups"]
        ),
    )
    for m in ("zero", "midpoint", "mean", "joint")
}
(out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
print("ARBITRARY_SUMMARY", json.dumps(result["summary"]), flush=True)
