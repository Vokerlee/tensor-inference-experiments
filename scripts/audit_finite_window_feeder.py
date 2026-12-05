"""Independently replay every retained finite source/cache service witness."""

import argparse
import gzip
import json
from itertools import product
from pathlib import Path
import resource

from array_evidence_audit import digest
from experiment_evidence import save_report, source_provenance
from finite_window_feeder_audit import audit


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "finite_window_feeder_audit.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    source = json.loads(args.source.read_text())
    assert source["status"] == "complete"
    assert len(source["selected"]) == len(source["parents"])
    channels = set()
    for parent in source["parents"]:
        assert digest(ROOT / parent["path"]) == parent["sha256"]
        doc = json.loads(gzip.decompress((ROOT / parent["path"]).read_bytes()))
        selection = next(o for o in source["selected"] if o["model"] == parent["model"])
        eligible = []
        for i, op in enumerate(doc["geometry"]["convolution_calls"]):
            if (
                op["groups"] == 1
                and op["channels"] % 128 == 0
                and list(op["kernel"])[-2:] == [3, 3]
                and list(op["stride"])[-2:] == [1, 1]
                and list(op["dilation"])[-2:] == [1, 1]
                and min(op["input_shape"][-2:]) >= 6
            ):
                eligible.append(i)
        assert selection["supported"] == bool(eligible)
        if selection["supported"]:
            assert selection["operator_index"] == eligible[0]
            assert (
                selection["operator"]
                == doc["geometry"]["convolution_calls"][selection["operator_index"]]
            )
            assert selection["resident_channels"] == selection["operator"]["channels"]
            channels.add(selection["resident_channels"])
    expected = {
        (channel, tile, mode, packing, port, cache)
        for channel, (tile, mode), packing, port, cache in product(
            channels,
            (
                (1, "window"),
                (1, "reduction"),
                (2, "window"),
                (2, "reduction"),
                (2, "coordinate"),
            ),
            (1, 2),
            ("1r1w", "1rw"),
            (1024, 4096, 16384),
        )
    }
    expected = {(*key, "window") for key in expected}
    if source.get("channel_order_control"):
        expected |= {(*key[:-1], "channel") for key in expected if key[2] != "window"}
    previous = None
    replayed = set()
    if "previous_report" in source:
        path = ROOT / source["previous_report"]
        assert digest(path) == source["previous_report_sha256"]
        previous = json.loads(path.read_text())
        assert (
            previous["status"] == "complete"
            and previous["parents"] == source["parents"]
        )
    assert len(source["cases"]) == len(expected)
    for row in source["cases"]:
        g, c = row["geometry"], row["contract"]
        expected.remove(
            (
                g["channels"],
                g["tile"],
                g["request_mode"],
                g["packing"],
                c["port"],
                c["cache_words"],
                g.get("loop_order", "window"),
            )
        )
        assert (g["height"], g["width"], g["banks"], g["bank_depth"]) == (
            6,
            6,
            128,
            1024,
        )
        assert (
            c["read_words"],
            c["write_words"],
            c["input_cells"],
            c["ready_windows"],
            c["producer_period"],
            c["sink_period"],
        ) == (128, 128, 2, 2, 1, 1)
    assert not expected
    output = args.output.resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="running",
        **provenance,
        source_report=str(args.source.resolve().relative_to(ROOT)),
        source_report_sha256=digest(args.source),
        cases=[],
        phases_checked=0,
        source_words_read=0,
        sram_words_written=0,
        limitations=[
            "Legal word service/ownership and finite capacity only; no matrix arithmetic, chip clocks, optimal schedule or energy.",
            "Spatial video slice records do not validate temporal inference.",
        ],
    )
    save_report(output / "report.json", report)
    for index, row in enumerate(source["cases"]):
        assert row["index"] == index
        if (
            previous is not None
            and row["geometry"].get("loop_order", "window") == "window"
        ):
            old = previous["cases"][row["prior_case_index"]]
            assert row["result"] == old["result"] and row["contract"] == old["contract"]
            assert {
                k: v for k, v in row["geometry"].items() if k != "loop_order"
            } == old["geometry"]
            if "witness" in old:
                assert (
                    row["witness"]["sha256"]
                    == old["witness"]["sha256"]
                    == digest(ROOT / old["witness"]["path"])
                )
            replayed.add(old["index"])
        result = dict(row["result"])
        if "witness" in row:
            path = ROOT / row["witness"]["path"]
            assert (
                path.stat().st_size == row["witness"]["bytes"]
                and digest(path) == row["witness"]["sha256"]
            )
            result.update(json.loads(gzip.decompress(path.read_bytes())))
        checked = audit(row["geometry"], row["contract"], result)
        report["cases"].append(dict(index=index, **checked))
        for key in ("phases_checked", "source_words_read", "sram_words_written"):
            report[key] += checked.get(key, 0)
        save_report(output / "report.json", report)
        print(f"audited {index}: feasible={checked['feasible']}", flush=True)
    assert len(report["cases"]) == len(source["cases"])
    if previous is not None:
        assert replayed == set(range(len(previous["cases"])))
    report.update(
        status="complete",
        maximum_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_report(output / "report.json", report)


if __name__ == "__main__":
    main()
