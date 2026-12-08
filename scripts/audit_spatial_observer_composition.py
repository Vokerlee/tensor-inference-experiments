"""Independent source-edge, observer word and padded reservation accounting."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import digest
from audit_spatial_source_packets import independent_cost
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def reconstruct(call, widths, case, lanes):
    h, w, k, n = call["shape"]
    tiles = (h // 4) * (w // 4)
    interior = 16 * tiles
    assert lanes in (16, 32, 64, 128)
    assert widths.shape == (tiles, 16) and np.isin(widths, (0, 4, 6, 8)).all()
    retained = int(np.count_nonzero(widths))
    assert retained + h * w - interior == call["retained_rows"]
    packet = independent_cost(call, widths, 4)
    metadata = packet["mode_header_bytes"] + packet["directory_bytes"]
    body = packet["coefficient_strip_bytes"] + packet["edge_stream_bytes"]
    panels = (n + 127) // 128
    writes = interior * k
    emit = retained * k
    observer = sum(
        interior * ((min(256, k - start) + lanes - 1) // lanes) * lanes
        for start in range(0, k, 256)
    )
    haar = not case.startswith("identity")
    assert call["source_transform_adds"] == (40 * tiles * k if haar else 0)
    assert call["integer_square_values"] == 3 * interior * ((k + 255) // 256) * 256
    encoded_write = metadata + body
    encoded_read = metadata + panels * body
    result = dict(
        layer=call["layer"],
        input_index=call["input_index"],
        shape=call["shape"],
        fine_writes_bytes=writes,
        fine_emit_reads_bytes=emit,
        observer_word_read_bytes=observer,
        inline_fine_edge_bytes=writes + emit,
        literal_fine_edge_bytes=writes + emit + observer,
        encoded_write_bytes=encoded_write,
        encoded_cached_read_bytes=encoded_read,
        encoded_edge_bytes=encoded_write + encoded_read,
        metadata_once_bytes=metadata,
        inline_packet_fine_bytes=16 * k if tiles else 0,
        literal_packet_fine_slot_bytes=16 * ((k + 255) // 256) * 256 if tiles else 0,
        valid_three_statistic_values=3 * interior * k,
        padded_three_statistic_values=3 * interior * ((k + 255) // 256) * 256,
        source_transform_adds=40 * tiles * k if haar else 0,
        source_transform_halves=20 * tiles * k if haar else 0,
        fixed_controls={},
    )
    for bits in (5, 6, 7, 8):
        stored = sum(
            ((h * w * (2 + (min(256, k - start) * bits + 7) // 8) + 63) // 64) * 64
            for start in range(0, k, 256)
        )
        direct = (panels + 1) * stored
        result["fixed_controls"][str(bits)] = dict(
            direct_edge_bytes=direct,
            encoded_saving_bytes=direct - result["encoded_edge_bytes"],
        )
    return result


def check_record(saved, expected):
    assert saved == expected


def check_totals(case):
    records = case["records"]
    expected = {
        key: sum(row[key] for row in records)
        for key in (
            "fine_writes_bytes",
            "fine_emit_reads_bytes",
            "observer_word_read_bytes",
            "inline_fine_edge_bytes",
            "literal_fine_edge_bytes",
            "encoded_write_bytes",
            "encoded_cached_read_bytes",
            "encoded_edge_bytes",
        )
    }
    assert case["totals"] == expected
    assert case["peak_inline_packet_fine_bytes"] == max(
        row["inline_packet_fine_bytes"] for row in records
    )
    assert case["peak_literal_packet_fine_slot_bytes"] == max(
        row["literal_packet_fine_slot_bytes"] for row in records
    )
    for bits in ("5", "6", "7", "8"):
        values = {
            key: sum(row["fixed_controls"][bits][key] for row in records)
            for key in ("direct_edge_bytes", "encoded_saving_bytes")
        }
        for mode in ("inline", "literal"):
            total = expected[mode + "_fine_edge_bytes"]
            saving = values["encoded_saving_bytes"]
            values[mode + "_subset_byte_energy_break_even"] = (
                saving / total if saving > 0 and total else None
            )
        assert case["controls"][bits] == values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "audit_spatial_source_packets.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    report = json.loads(args.profile.read_text())
    assert report["status"] == "complete" and not report["experiments"]["dirty"]
    path = ROOT / report["parent"]["path"]
    assert digest(path) == report["parent"]["sha256"]
    parent = json.loads(gzip.decompress(path.read_bytes()))
    assert parent["status"] == "complete" and parent["settings"] == report["settings"]
    originals = {
        case["case"]: case for case in parent["cases"] if "energy-t" in case["case"]
    }
    assert [case["case"] for case in report["cases"]] == list(originals)
    checked = []
    for case in report["cases"]:
        original = originals[case["case"]]
        array = ROOT / case["array"]["path"]
        assert digest(array) == case["array"]["sha256"] == original["arrays_sha256"]
        assert case["inherited_metrics"] == {
            key: value
            for key, value in original["metrics"].items()
            if key != "predictions"
        }
        assert len(case["records"]) == len(original["calls"])
        with np.load(array, allow_pickle=False) as data:
            for record, call in zip(case["records"], original["calls"], strict=True):
                check_record(
                    record,
                    reconstruct(
                        call,
                        data[call["trace_prefix"] + "-widths"],
                        case["case"],
                        report["observer_lanes"],
                    ),
                )
        check_totals(case)
        checked.append(
            dict(
                case=case["case"],
                calls=len(case["records"]),
                array_sha256=digest(array),
            )
        )
        print("AUDITED", checked[-1], flush=True)
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            **provenance,
            profile=dict(path=str(args.profile), sha256=digest(args.profile)),
            checked=checked,
            scope="Independent source byte extents, padded observer slots/words, saved operation inventories, all fixed controls and case aggregates. No numerical hidden-source, network quality, physical transaction, energy or schedule proof.",
        ),
    )


if __name__ == "__main__":
    main()
