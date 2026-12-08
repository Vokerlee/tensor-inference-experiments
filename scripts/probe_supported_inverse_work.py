"""Read preserved headers to compare eager, pruned and reused-scale graphs.

No checkpoint, neural tensor or receiving matrix product is opened. Additional
cost-aware admissions are opportunities only: their output errors are untested.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from axis_post_service import floors
from experiment_evidence import save_report, source_provenance
from supported_inverse_work import SupportedInverseWork

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as stream:
        return json.load(stream)


def opportunity(record, axis, ratio):
    active = np.asarray(record["source_active"], bool).reshape(4, 4, -1)
    steps = np.asarray(record["baseline_steps"], np.float32).reshape(4, 4, -1)
    if axis == "column":
        active, steps = active.swapaxes(0, 1), steps.swapaxes(0, 1)
    early = active.sum(1)
    late = active[:, :3].any(1).astype(int) + active[:, 1:].any(1)
    maximum = np.where(active, steps, 0).max(1)
    minimum = np.where(active, steps, np.float32(np.inf)).min(1)
    # A shared scale is formed once, then used by one or two live outputs.
    return (late + (late > 0) < 2 * early) & (
        maximum.astype(np.float64) <= ratio * minimum.astype(np.float64)
    )


def run(source, details, receivers):
    source_report = load(source)
    if digest(details) != source_report["details_sha256"]:
        raise ValueError("source detail container changed")
    records = {}
    with gzip.open(details, "rt") as stream:
        for line in stream:
            record = json.loads(line)
            records.setdefault(record["operator"], []).append(record)
    result = {}
    operator_plans = []
    for axis, path in receivers.items():
        receiver = load(path)
        totals = {}
        for index, op in enumerate(receiver["operators"]):
            assert op["weight_shape"][0] % 128 == 0
            panels = op["weight_shape"][0] // 128
            m = records[index][0]["source_shape"][1]
            modes = {
                name: dict(source="coordinate", kind="off")
                for name in receiver["cases"]
            }
            modes[axis + "-early"]["source"] = axis
            modes[axis + "-late"] = dict(source=axis, kind="on")
            for ratio in (1.5, 2.0, 4.0):
                modes[f"range{ratio}"] = dict(
                    source=f"{axis}/ratio{ratio}", kind="saved"
                )
                modes[f"reuse-aware{ratio}"] = dict(
                    source=axis, kind="opportunity", ratio=ratio
                )
            for name, mode in modes.items():
                states = {
                    reuse: SupportedInverseWork(m, precombine=reuse)
                    for reuse in (False, True)
                }
                extra = 0
                for record in records[index]:
                    current = record["controls"][mode["source"]]
                    norms = np.asarray(current["code_l1"], np.int32).reshape(4, 4, m)
                    if axis == "row":
                        norms = norms.swapaxes(0, 1)
                    if mode["kind"] == "on":
                        flags = np.ones((4, m), bool)
                    elif mode["kind"] == "off":
                        flags = np.zeros((4, m), bool)
                    elif mode["kind"] == "saved":
                        flags = np.asarray(current["decision"]["admitted"], bool)
                    else:
                        flags = opportunity(record, axis, mode["ratio"])
                        old = np.asarray(
                            record["controls"][f"{axis}/ratio{mode['ratio']}"][
                                "decision"
                            ]["admitted"],
                            bool,
                        )
                        assert not np.any(old & ~flags)
                        extra += int((flags & ~old).sum())
                        base = np.asarray(
                            record["controls"]["coordinate"]["code_l1"], np.int32
                        ).reshape(4, 4, m)
                        if axis == "row":
                            base = base.swapaxes(0, 1)
                        norms = np.where(flags[None], norms, base)
                    for state in states.values():
                        state.group(norms > 0, flags)
                for reuse, state in states.items():
                    key = name + ("/precombined" if reuse else "/sequential")
                    item = state.report()
                    operator_plans.append(
                        dict(operator=index, axis=axis, key=key, panels=panels, **item)
                    )
                    total = totals.setdefault(key, {})
                    for field, value in item.items():
                        if field.endswith("vectors"):
                            total[field] = total.get(field, 0) + value * panels
                    total["additional_admitted_groups"] = (
                        total.get("additional_admitted_groups", 0) + extra * panels
                    )
                    if mode["kind"] != "opportunity":
                        assert (
                            item["array_vectors"] * panels
                            == op["cases"][name]["work"]["issued_native_int8_vectors"]
                        )
                        if not reuse:
                            assert item["source_scale_vectors"] * panels == sum(
                                p["output_scale_vectors"]
                                for p in op["cases"][name]["work"]["panels"]
                            )
        for key, total in totals.items():
            total["necessary_service"] = {}
            for copies in (0, 1):
                # Conservative simple ALU charge for first assignments/leading
                # negations as an alternative to free wiring; neither is actual
                # target hardware. This brackets control costs, not dependencies.
                actions = total["inverse_add_vectors"] + copies * (
                    total["first_assignment_vectors"]
                    + total["leading_negation_vectors"]
                )
                for rate in (1, 2, 4, 8):
                    total["necessary_service"][f"copy-sign{copies}/rate{rate}"] = (
                        floors(
                            total["array_vectors"],
                            actions,
                            total["source_scale_vectors"],
                            total["weight_or_retirement_scale_vectors"],
                            rate,
                        )
                    )
        result[axis] = totals
    return dict(
        status="complete",
        axes=result,
        source_groups=sum(map(len, records.values())),
        operator_plans=operator_plans,
        limitations=[
            "Known-zero structural action plan only. No signed-zero-preserving sparse inverse or precombined-scale arithmetic is executed by this screen.",
            "Saved policies inherit their old numerical evidence. Reuse-aware opportunities change admission: their source/output error has not been evaluated.",
            "A precombined ON scale uses one512B transient vector and changes FP32 association. No new tensor output arrays or range observer are introduced.",
            "Both memory/action plans omit frontend/current-policy/finite-port/dependency costs; service numbers are necessary aggregate floors, not achievable cycles or energy.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "details", "column", "row", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "supported_inverse_work.py",
            "axis_post_service.py",
            "experiment_evidence.py",
            "array_evidence_audit.py",
        ),
    )
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            **run(
                args.source,
                args.details,
                {a: getattr(args, a) for a in ("column", "row")},
            ),
            **provenance,
            parents={
                key: digest(getattr(args, key))
                for key in ("source", "details", "column", "row")
            },
        ),
    )


if __name__ == "__main__":
    main()
