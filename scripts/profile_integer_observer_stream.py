"""Exact observer values and finite prepared-code source service controls."""

import argparse
from dataclasses import asdict
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import array_identity, digest
from experiment_evidence import save_report, source_provenance
from integer_observer_lut import fields, logical_contents, observe128, observe_rows
from integer_observer_stream import Contract, schedule
from integer_packet_budget import observe


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    Path(__file__).name,
    "integer_observer_lut.py",
    "integer_observer_stream.py",
    "integer_packet_budget.py",
    "integer_precision_budget.py",
    "array_evidence_audit.py",
    "experiment_evidence.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(ROOT, SOURCES)
    parent = json.loads(gzip.decompress(args.packet_report.read_bytes()))
    native = parent["native_roundtrip"]
    path = args.packet_report.parent / "roundtrip.npz"
    assert parent["status"] == "complete" and digest(path) == native["arrays_sha256"]
    args.output.resolve().relative_to(ROOT / "results")
    args.output.mkdir(exist_ok=False)
    with np.load(path, allow_pickle=False) as data:
        codes = data["fine_codes"]
    assert codes.ndim == 3 and codes.shape[-1] % 256 == 0
    old = observe(codes.reshape(-1, 1, 128))
    np.testing.assert_array_equal(observe128(codes.reshape(-1, 1, 128)), old)
    grouped = observe_rows(codes.reshape(-1, codes.shape[-1])).reshape(-1, 3)
    np.testing.assert_array_equal(grouped, old.reshape(-1, 8, 3).sum(1))
    all_codes = np.arange(-127, 128, dtype=np.int16)
    scalar = fields(all_codes)
    repeated = np.broadcast_to(all_codes[:, None, None], (255, 1, 128)).astype(np.int8)
    np.testing.assert_array_equal(scalar, observe(repeated)[:, 0] // 32)
    report = dict(
        status="running",
        **provenance,
        parent=dict(
            path=str(args.packet_report.resolve().relative_to(ROOT)),
            sha256=digest(args.packet_report),
        ),
        array=dict(path=str(path.resolve().relative_to(ROOT)), sha256=digest(path)),
        numerical=dict(
            shape=list(codes.shape),
            checked_codes=codes.size,
            checked_32value_cells=old.shape[0] * 4,
            scalar_field_table=scalar.tolist(),
            group256_statistics=grouped.tolist(),
            statistics_identity=array_identity(grouped),
            coefficient_fields_equal=True,
        ),
        logical_contents=logical_contents(),
        early_reuse_controls=True,
        datasets=[],
        scope=[
            "Known exact lookup/remainder and bounded interleaving controls, not a new quantization principle or selected PhD novelty.",
            "All codes are already range-quantized and resident in fixed256B source slots with2B exponents; source preparation, bank refill, transforms, exponent alignment and policy/controller/packing remain outside.",
            "One L-byte word read per opportunity, L replicated lookup lanes, fully pipelined binary tree and three feedback adders. Dedicated context register bank supports one read/one write with the declared forwarding option; grouped summary output sustains one9B write.",
            "All supplied groups can be addressed at any opportunity. Round-robin changes their read order; compatibility with producer order or the receiving K-major schedule is not established.",
            "ROM bits, logical staged registers, instantiated adders and valid work counts are distinct. Masked lanes do not prove physical clock gating, mapped area or energy.",
            "Source-code, exponent and summary arenas are listed simultaneously as a conservative declared layout, not minimum liveness or joint ARG/RESULT/weight fit.",
            "Service ticks and idle counts belong to this explicit staged graph, not measured/predicted target clocks or full-model speedup. Source word reads here are the only priced memory edge.",
            "Native numerical check uses one old packet witness; no new model inference, task metric, source grid, output tensor or quality claim. Synthetic tail lengths are not new neural-network calls.",
            "Early context reuse is a separate known stronger control: the next first partial initializes while older operations remain in flight. Extra group-ID pipeline tags are charged and an independent symbolic ownership audit checks every read/write. Conservative reuse waits for the last write.",
            "Summary slots reserve9B but only contain50 field bits plus padding here; the existing2B exponent sidecar is unchanged and unread. No free exponent fetch/combined-record packing is credited. Initial descriptor setup is outside this prepared-source observer service.",
        ],
    )
    for name, lengths in (
        ("native", [256] * len(grouped)),
        ("tail-controls", [1, 31, 32, 33, 127, 128, 129, 255, 256]),
    ):
        profiles = []
        for lanes, contexts, latency, forwarding, early_reuse in product(
            (16, 32, 64, 128), (1, 2, 4, 8, 16), (1, 2, 4), (True, False), (False, True)
        ):
            c = Contract(lanes, contexts, 1, latency, forwarding, early_reuse)
            trace = schedule(lengths, c)
            trace.pop("lengths")
            if name == "native":
                trace.pop("events")
            assert trace["contract"] == asdict(c)
            profiles.append(trace)
        report["datasets"].append(dict(name=name, lengths=lengths, profiles=profiles))
        save_report(args.output / "report.json", report)
        print("COMPLETE", name, len(lengths), len(profiles), flush=True)
    report["status"] = "complete"
    save_report(args.output / "report.json", report)


if __name__ == "__main__":
    main()
