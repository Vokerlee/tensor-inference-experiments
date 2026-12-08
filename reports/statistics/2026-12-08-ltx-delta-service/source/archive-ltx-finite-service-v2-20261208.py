"""Audit finite dependency traces and preserve the declared sensitivity model."""

import json
from math import ceil
from pathlib import Path
import shutil

from archive_statistics import archive, verify
from array_evidence_audit import digest


root = Path.cwd()
ops = root.parents[1] / ".research-local/autonomous-20261205"
name = "ltx-delta-finite-service-v2-private-20261208"
path = root / "results" / name / "report.json"
report = json.loads(path.read_text())
assert report["status"] == "complete" and not report["experiments"]["dirty"]
assert digest(ops / (name + ".py")) == report["prototype_sha256"]
checks = 0
summary = []
for case in report["cases"]:
    bandwidth = case["read_bytes_per_tick"]
    for call in case["calls"]:
        for trace in call["first_cohort_trace"].values():
            ends = {"control": ceil(32 / bandwidth)}

            def node(label, dependencies, work):
                ends[label] = max((ends[key] for key in dependencies), default=0) + work
                return label

            for index, row in enumerate(trace):
                previous = index - 1
                read = node(f"r{index}", [f"r{previous}" if index else "control"], ceil(row["body_bytes"] / bandwidth))
                packed = row["mode"] in ("PACKED", "SPARSE", "DELTA_PACKED", "DELTA_SPARSE")
                unpack_work = ceil(256 / case["unpack_values_per_tick"]) if packed else 0
                add_work = ceil(256 / case["prefix_values_per_tick"]) if row["mode"].startswith("DELTA") else 0
                if case["topology"] == "shared":
                    deps = [read] + ([f"p{previous}"] if index else [])
                    unpack = node(f"u{index}", deps, unpack_work + add_work)
                    prefix = node(f"p{index}", [unpack], 0)
                else:
                    unpack = node(f"u{index}", [read] + ([f"u{previous}"] if index else []), unpack_work)
                    prefix = node(f"p{index}", [unpack] + ([f"p{previous}"] if index else []), add_work)
                write = node(f"w{index}", [prefix] + ([f"w{previous}"] if index else []), 1)
                assert [ends[key] for key in (read, unpack, prefix, write)] == [row[key] for key in ("read_end", "unpack_end", "prefix_end", "write_end")]
                checks += 1
    totals = case["totals"]
    summary.append(dict(bandwidth=bandwidth, unpack=case["unpack_values_per_tick"],
                        prefix=case["prefix_values_per_tick"], topology=case["topology"],
                        ratios={str(rate): totals["candidate_rate" + str(rate)] / totals["baseline_rate" + str(rate)] for rate in (1, 5, 10)}))
assert checks == 9216 and len(report["cases"]) == 24
assert report["local_decode_products_all_32_n_panels"] == 3932160
assert report["physical_32b_source_read_scenario"]["array_input_bytes_unchanged"] == 1006632960
assert report["physical_32b_source_read_scenario"]["array_output_bytes_unchanged"] == 2013265920
state = json.loads((ops / (name + "-state.json")).read_text())
assert state["status"] == "complete" and state["exit_code"] == 0
profile = [json.loads(line) for line in (ops / (name + ".log")).read_text().splitlines() if line.startswith('{"phase":')][-1]
events = {key: int(value) for key, value in (line.split() for line in profile["events"].splitlines())}
assert not any(events.values())
folder = root / "reports/statistics/2026-12-08-ltx-delta-service"
archive(root, folder, [path])
verify(folder)
(folder / "source").mkdir()
for filename in (name + ".py", Path(__file__).name):
    shutil.copyfile(ops / filename, folder / "source" / filename)
proof = dict(status="complete", dependency_graph_timestamp_checks=checks, case_summary=summary,
             source_prototype_sha256=report["prototype_sha256"], archive_auditor_sha256=digest(Path(__file__)),
             peak_bytes=int(profile["memory_peak"]), events=events,
             local_decode_products_all_n=3932160,
             optional_result_reuse_products_all_n=3930624,
             result_reuse_requires="Additionalraw-resultstate/reusecontrol; notimpliedbycompression-onlyREPEAT+inputcodeformat.")
(folder / "evidence.json").write_text(json.dumps(proof, indent=2) + "\n")
print(json.dumps(proof, indent=2))
