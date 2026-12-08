"""Independent numerical source fields and complete observer timeline replay."""

import argparse
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from integer_observer_stream_audit import audit


ROOT = Path(__file__).resolve().parents[1]


def original_fields(codes):
    values = codes.astype(np.int32)
    result = [values**2]
    for bits in (4, 6):
        step = 2 ** (8 - bits)
        coarse = np.clip(
            np.rint(values.astype(np.float64) / step),
            -(2 ** (bits - 1)),
            2 ** (bits - 1) - 1,
        )
        result.append((values - step * coarse.astype(np.int32)) ** 2)
    return np.stack(result, axis=-1).astype(np.uint32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT,
        (
            Path(__file__).name,
            "integer_observer_stream_audit.py",
            "array_evidence_audit.py",
            "experiment_evidence.py",
        ),
    )
    report = json.loads(args.profile.read_text())
    assert report["status"] == "complete" and not report["experiments"]["dirty"]
    parent_path = ROOT / report["parent"]["path"]
    assert digest(parent_path) == report["parent"]["sha256"]
    parent = json.loads(gzip.decompress(parent_path.read_bytes()))
    path = ROOT / report["array"]["path"]
    assert (
        digest(path)
        == report["array"]["sha256"]
        == parent["native_roundtrip"]["arrays_sha256"]
    )
    with np.load(path, allow_pickle=False) as data:
        codes = data["fine_codes"]
    assert codes.dtype == np.int8 and np.all(codes != -128)
    expected = original_fields(codes.reshape(-1, 256)).sum(1, dtype=np.uint32)
    numerical = report["numerical"]
    assert numerical["shape"] == list(codes.shape)
    assert numerical["checked_codes"] == codes.size
    assert numerical["checked_32value_cells"] == codes.size // 32
    assert numerical["coefficient_fields_equal"]
    assert numerical["group256_statistics"] == expected.tolist()
    assert numerical["statistics_identity"] == array_identity(expected)
    table = original_fields(np.arange(-127, 128, dtype=np.int16))
    assert numerical["scalar_field_table"] == table.tolist()
    assert [(int(value) * 256).bit_length() for value in table.max(0)] == [22, 16, 12]
    assert report["logical_contents"] == dict(
        entries=[128, 16, 8, 4],
        value_bits=[14, 7, 8, 3],
        bits_per_lookup_lane=1980,
        joint_table_bits_per_lookup_lane=6656,
        group256_accumulator_bits=[22, 16, 12],
    )
    assert [row["name"] for row in report["datasets"]] == ["native", "tail-controls"]
    checked = []
    for dataset in report["datasets"]:
        lengths = dataset["lengths"]
        if dataset["name"] == "native":
            assert lengths == [256] * len(expected)
        else:
            assert lengths == [1, 31, 32, 33, 127, 128, 129, 255, 256]
        contracts = set()
        events = 0
        for trace in dataset["profiles"]:
            c = trace["contract"]
            assert c["lookup_latency"] == 1
            keys = ("lanes", "contexts", "adder_latency", "same_tick_forwarding")
            if report.get("early_reuse_controls"):
                keys += ("early_reuse",)
            contracts.add(tuple(c[key] for key in keys))
            result = audit(trace, lengths)
            events += result["events"]
        dimensions = ((16, 32, 64, 128), (1, 2, 4, 8, 16), (1, 2, 4), (True, False))
        if report.get("early_reuse_controls"):
            dimensions += ((False, True),)
        assert contracts == set(product(*dimensions))
        assert (
            len(dataset["profiles"])
            == len(contracts)
            == (240 if report.get("early_reuse_controls") else 120)
        )
        checked.append(
            dict(
                dataset=dataset["name"],
                profiles=len(contracts),
                events=events,
                groups=len(lengths),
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
            checked_codes=codes.size,
            checked=checked,
            scope="Independent scalar fields, all group sums, complete clock-step traces/recorded event hashes, symbolic register ownership, resource inventories and coverage. No source encoder, refill/controller/consumer timing or physical area/energy proof.",
        ),
    )


if __name__ == "__main__":
    main()
