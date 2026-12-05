"""Finite spatial source cohorts from already recorded modern decoder shapes.

No model execution or tensor arithmetic is performed. Three source/cache/request
contracts are not whole-layer performance, quality or energy results. Video
entries contribute one spatial slice, not a complete temporal convolution.
"""

import argparse
from dataclasses import asdict
import gzip
import hashlib
import os
import json
from pathlib import Path
import resource

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from finite_window_feeder import Contract, Geometry, schedule


ROOT = Path(__file__).resolve().parents[1]


def selected_shapes(paths):
    parents, selected = [], []
    for path in paths:
        document = json.loads(gzip.decompress(path.read_bytes()))
        parent = dict(
            path=str(path.resolve().relative_to(ROOT)),
            sha256=digest(path),
            model=document["model"],
        )
        parents.append(parent)
        candidates = [
            (i, o)
            for i, o in enumerate(document["geometry"]["convolution_calls"])
            if o["groups"] == 1
            and o["channels"] % 128 == 0
            and tuple(o["kernel"])[-2:] == (3, 3)
            and tuple(o["stride"])[-2:] == (1, 1)
            and tuple(o["dilation"])[-2:] == (1, 1)
            and min(o["input_shape"][-2:]) >= 6
        ]
        if not candidates:
            selected.append(
                dict(
                    model=document["model"],
                    supported=False,
                    reason="no aligned dense spatial3x3 representative",
                )
            )
            continue
        index, op = candidates[0]
        selected.append(
            dict(
                model=document["model"],
                supported=True,
                operator_index=index,
                operator=op,
                resident_channels=op["channels"],
                scope="hypothetical6x6 spatial source cohort; one temporal slice for3D, no temporal accumulation or full-layer schedule",
            )
        )
    return parents, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "finite_window_feeder.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    parents, selected = selected_shapes(args.profiles)
    channels = sorted({o["resident_channels"] for o in selected if o["supported"]})
    assert channels
    previous = json.loads(args.previous.read_text()) if args.previous else None
    if previous is not None:
        assert previous["status"] == "complete" and previous["parents"] == parents

    def identity(row):
        geometry = {k: v for k, v in row["geometry"].items() if k != "loop_order"}
        return json.dumps([geometry, row["contract"]], sort_keys=True)

    old_cases = {identity(row): row for row in previous["cases"]} if previous else {}
    stored = {}
    replayed = 0
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        parents=parents,
        selected=selected,
        cases=[],
        limitations=[
            "Geometry-only hypothetical6x6 source cohorts; not new network inputs, neural arithmetic or final-quality results.",
            "Source SRAM holds each finite cohort; rolling overwrite, producer fanout and inter-cohort halo reuse are not modeled.",
            "Prepared128-value cells arrive at an assumed rate. Quantizer/statistic latency, energy and original-source retention are outside this model.",
            "A sink accepts source-data work items at a declared period; it is not a matrix/vector unit or physical chip clock.",
            "Full-window, K-group and four-tap coordinate gather alternatives have different transform/setup costs, not modeled as equal compute.",
            "One spatial slice of a3Dcall does not validate temporal chunking, accumulation or cache lifetimes.",
            "Independent bank addressing and separate aggregate read/write buses are explicit assumptions; no target routing or energy claim.",
            "Cache service is one feasible deterministic policy, not an optimality/lower-bound proof.",
        ],
    )
    report["channel_order_control"] = True
    report["limitations"].append(
        "Channel-major source order changes partial-sum and weight lifetimes/association; these costs and numerical validity are not inferred from source service."
    )
    if args.previous:
        report.update(
            previous_report=str(args.previous.resolve().relative_to(ROOT)),
            previous_report_sha256=digest(args.previous),
        )
    save_report(output / "report.json", report)
    for channel_count in channels:
        for order in ("window", "channel"):
            for tile, mode in (
                (1, "window"),
                (1, "reduction"),
                (2, "window"),
                (2, "reduction"),
                (2, "coordinate"),
            ):
                if order == "channel" and mode == "window":
                    continue
                for packing in (1, 2):
                    for port in ("1r1w", "1rw"):
                        for cache in (1024, 4096, 16384):
                            g = Geometry(
                                6,
                                6,
                                channel_count,
                                tile=tile,
                                packing=packing,
                                banks=128,
                                bank_depth=1024,
                                request_mode=mode,
                                loop_order=order,
                            )
                            c = Contract(cache_words=cache, port=port)
                            result = schedule(g, c)
                            summary = {
                                k: v
                                for k, v in result.items()
                                if k not in ("trace", "completion")
                            }
                            row = dict(
                                index=len(report["cases"]),
                                geometry=asdict(g),
                                contract=asdict(c),
                                result=summary,
                            )
                            prior = (
                                old_cases.get(identity(row))
                                if order == "window"
                                else None
                            )
                            if previous is not None and order == "window":
                                assert prior is not None and prior["result"] == summary
                                row["prior_case_index"] = prior["index"]
                                replayed += 1
                            if result["feasible"]:
                                raw = (
                                    json.dumps(
                                        dict(
                                            trace=result["trace"],
                                            completion=result["completion"],
                                        ),
                                        separators=(",", ":"),
                                    )
                                    + "\n"
                                ).encode()
                                packed = gzip.compress(raw, compresslevel=6, mtime=0)
                                sha = hashlib.sha256(packed).hexdigest()
                                path = output / f"case{row['index']:03d}.json.gz"
                                if prior is not None:
                                    assert sha == prior["witness"]["sha256"]
                                    prior_path = ROOT / prior["witness"]["path"]
                                    assert digest(prior_path) == sha
                                    stored[sha] = prior_path
                                if sha in stored:
                                    os.link(stored[sha], path)
                                else:
                                    path.write_bytes(packed)
                                    stored[sha] = path
                                row["witness"] = dict(
                                    path=str(path.relative_to(ROOT)),
                                    sha256=sha,
                                    bytes=path.stat().st_size,
                                )
                            report["cases"].append(row)
                            save_report(output / "report.json", report)
                            print(
                                f"case {row['index']}: C{channel_count} t{tile}/{mode} {order} pack{packing} {port} cache{cache} feasible={result['feasible']}",
                                flush=True,
                            )
    if previous is not None:
        assert replayed == len(previous["cases"])
    report["previous_cases_replayed"] = replayed
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
