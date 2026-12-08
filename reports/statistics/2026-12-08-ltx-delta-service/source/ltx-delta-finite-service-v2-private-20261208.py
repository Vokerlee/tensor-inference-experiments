"""Finite two-cohort source-decode sensitivity; all rates are declared models."""

from collections import Counter
import itertools
import json
from math import ceil
from pathlib import Path
import sys

from array_evidence_audit import digest
from experiment_evidence import source_provenance


def frontend(family, candidate, bandwidth, unpack_lanes, add_lanes, topology):
    # One separate32B control read/cohort; no free subword control transaction.
    memory = ceil(32 / bandwidth)
    unpack = prefix = write = 0
    trace = []
    for row in family["rows"]:
        mode = row["mode"] if candidate else row["baseline_mode"]
        body = row["candidate_body_bytes"] if candidate else row["baseline_body_bytes"]
        memory += ceil(body / bandwidth)
        unpack_work = ceil(256 / unpack_lanes) if mode in ("PACKED", "SPARSE", "DELTA_PACKED", "DELTA_SPARSE") else 0
        add_work = ceil(256 / add_lanes) if mode.startswith("DELTA") else 0
        if topology == "shared":
            unpack = max(unpack, memory) + unpack_work + add_work
            prefix = unpack
        else:
            unpack = max(unpack, memory) + unpack_work
            prefix = max(prefix, unpack) + add_work
        # Declared full-row write port, NOT inferred from the array input width.
        write = max(write, prefix) + 1
        trace.append(dict(mode=mode, body_bytes=body, read_end=memory,
                          unpack_end=unpack, prefix_end=prefix, write_end=write))
    return write, trace


def replay(frontend_times, core_rate):
    front_end = back_end = 0
    completions = []
    for index, work in enumerate(frontend_times):
        buffer_free = completions[index - 2] if index >= 2 else 0
        front_end = max(front_end, buffer_free) + work
        back_end = max(back_end, front_end) + ceil(16 * 32 / core_rate)
        completions.append(back_end)
    return back_end


root = Path.cwd()
path = root / "results/ltx-delta-group-control-private-20261208/report.json"
source = json.loads(path.read_text())
assert source["status"] == "complete"
modules = sorted({Path(m.__file__).name for m in tuple(sys.modules.values()) if getattr(m, "__file__", None) and Path(m.__file__).resolve().parent == root / "scripts"})
report = dict(status="running", **source_provenance(root, modules), prototype_sha256=digest(Path(__file__)),
              parent_report_sha256=digest(path), cases=[], limitations=[
                  "Analytical finite pipeline sensitivity on old actual rowmodes, not hardware timings. BW32/64/128B, unpack32/128values, add32/128values per abstracttick; separate orsharedunpack/prefix resources. RAW8 bypassesunpacker, repeatsreusepreviousq. Eachcohorthas16rows,32Npanels; allrows ordinaryMMA, including repeatedq. No resultprefix orrepeat-resultcache.",
                  "One32Bmetadataread/cohort onbothsides; bodiesalready32Baligned. Outputwrite256B/tick is a declared independent port, not inferred fromexistinginterface. UnpackedintermediateFIFO16rows, packedinputcohort<=4096B+32B, previousqdouble512B, decoded2cohorts8192B; total<=16928B excludingmisccontrol. This is a finitecapacityschedule, not physical bank/routing/area proof.",
                  "Unpack256values/row chargesdense/masked fill uniformly. Independentprefix stage orderedperrow; sharedstage paysserialunpack+add. Rawbypass haszero unpackwork butstillpaysread/write. Different circuit/rate/energy assumptions canchangeoutcome.",
                  "Two decodedcohortslots recycleonlyafter backendfinishes32panels; eachcall begins withcoldpipeline. Wslab residency/load/programming and output/Ksum services are omittedoptimisticallyonbothsides. No sourceproducer encoding, rawgroupwidth detector, realweightzero filtering orenergy measured.",
                  "Backend1/5/10products perabstracttick are hypotheticalservice ratios, not photonic/nvidia/chip performance. Existingphysicalinput/output widths unchanged; fasterbackend wouldneedmatchinglocalports/clockdomain. No analogintegerexactness assumed.",
              ])
cohorts = sum(len(o["families"]) for o in source["operators"])
rows = source["totals"]["source_rows"]
report["local_decode_products_per_n_panel"] = rows
report["local_decode_products_all_32_n_panels"] = rows * 32
report["optional_repeat_result_reuse_products_per_n_panel"] = source["totals"]["product_requests_per_n_panel"]
report["physical_32b_source_read_scenario"] = dict(
    baseline=source["totals"]["baseline_body_bytes"] + cohorts * 32,
    candidate=source["totals"]["candidate_body_bytes"] + cohorts * 32,
    saved=source["totals"]["baseline_body_bytes"] - source["totals"]["candidate_body_bytes"],
    array_input_bytes_unchanged=rows * 32 * 256,
    array_output_bytes_unchanged=rows * 32 * 512,
    conditions="Coalescedrowbodies+one32Bcontrolread/cohort, onecompressedfetchreusedacrossALLN, allsourceqrowsordinaryMMA. Interfacebytesarenotwholeenergy andmustnotbeassignedunitenergyacrossdifferenthops.")
for bandwidth, unpack_lanes, add_lanes, topology in itertools.product((32, 64, 128), (32, 128), (32, 128), ("shared", "separate")):
    calls = []
    aggregate = Counter()
    for operator in source["operators"]:
        times = [[], []]
        for family in operator["families"]:
            for candidate in (False, True):
                duration, trace = frontend(family, candidate, bandwidth, unpack_lanes, add_lanes, topology)
                times[int(candidate)].append(duration)
        values = {str(rate): dict(baseline=replay(times[0], rate), candidate=replay(times[1], rate)) for rate in (1, 5, 10)}
        calls.append(dict(step=operator["step"], block=operator["block"], operation=operator["operation"],
                          frontend_baseline=sum(times[0]), frontend_candidate=sum(times[1]), backend=values,
                          first_cohort_trace={str(candidate): frontend(operator["families"][0], candidate, bandwidth, unpack_lanes, add_lanes, topology)[1] for candidate in (False, True)}))
        for rate, value in values.items():
            aggregate["baseline_rate" + rate] += value["baseline"]
            aggregate["candidate_rate" + rate] += value["candidate"]
    report["cases"].append(dict(read_bytes_per_tick=bandwidth, unpack_values_per_tick=unpack_lanes,
                                prefix_values_per_tick=add_lanes, topology=topology, calls=calls, totals=dict(aggregate)))
assert report["local_decode_products_all_32_n_panels"] == 3932160
report["status"] = "complete"
out = root / "results/ltx-delta-finite-service-v2-private-20261208"
out.mkdir(exist_ok=False)
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status="complete", cases=len(report["cases"]), bytes=report["physical_32b_source_read_scenario"],
                      examples=[c for c in report["cases"] if c["read_bytes_per_tick"] == 64 and c["unpack_values_per_tick"] == 128 and c["prefix_values_per_tick"] == 32]), indent=2))
