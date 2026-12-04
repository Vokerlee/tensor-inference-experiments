"""Independent exact-grid, recurrent prefix and final-bank audit.

No codec or producer imports. FP64 powers-of-two arithmetic is used ONLY
as an independent offline admission oracle for these bounded samples, not
as a proposed hardware datapath. Physical energy and latency are not audited.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from array_evidence_audit import digest, round_bf16
from experiment_evidence import save_report, source_provenance


ROOT = Path(__file__).resolve().parents[1]


def read_report(directory):
    raw = directory / "report.json"
    payload = (
        raw.read_bytes()
        if raw.is_file()
        else gzip.decompress((directory / "report.json.gz").read_bytes())
    )
    report = json.loads(payload)
    if report["status"] != "complete":
        raise ValueError("complete evidence required")
    return report, hashlib.sha256(payload).hexdigest()


def load_arrays(directory, record):
    name = record["arrays"]
    if Path(name).name != name or name in (".", ".."):
        raise ValueError("one local array filename required")
    path = directory / name
    if digest(path) != record["arrays_sha256"]:
        raise ValueError("array container SHA256 mismatch")
    return np.load(path, allow_pickle=False)


def exact(actual, expected):
    if (
        actual.dtype != expected.dtype
        or actual.shape != expected.shape
        or (actual.tobytes() != expected.tobytes())
    ):
        raise ValueError("independent array or FP32 byte check failed")


def check_record(record, arrays, scaled, exponents):
    rows, groups, columns = scaled.shape
    if rows != 4 or columns % 128 or record["shape"] != list(scaled.shape):
        raise ValueError("unsupported or changed sample geometry")
    panels = columns // 128
    expected_words = np.empty((groups, panels), dtype=np.uint8)
    expected_ell = np.empty((groups, 4, panels), dtype=np.int16)
    accumulator = np.zeros((4, columns), dtype=np.float32)
    common = np.full((4, panels), 32767, dtype=np.int32)
    stale_tail = np.zeros((panels, 128), dtype=np.uint32)
    for group in range(groups):
        accumulator += scaled[:, group]
        if (
            hashlib.sha256(accumulator.tobytes()).hexdigest()
            != record["prefix_sha256"][group]
        ):
            raise ValueError("FP32 prefix hash differs from independent ordered sum")
        common = np.minimum(common, exponents[:, group])
        expected_ell[group] = common
        vectors = accumulator.reshape(4, panels, 128)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            normalized = np.ldexp(vectors.astype(np.float64), -common[:, :, None])
        eligible = (
            np.isfinite(normalized)
            & (normalized == np.rint(normalized))
            & (normalized >= -(1 << 23))
            & (normalized < (1 << 23))
            & (vectors.view(np.uint32) != 0x80000000)
        )
        compress = eligible.all(axis=(0, 2))
        expected_words[group] = np.where(compress, 3, 4)
        stale_tail[~compress] = vectors[3, ~compress].view(np.uint32)
    exact(arrays["written_words"], expected_words)
    expected_reads = np.zeros_like(expected_words)
    expected_reads[1:] = expected_words[:-1]
    exact(arrays["read_words"], expected_reads)
    expected_loads = np.ones_like(expected_words)
    expected_loads[0] = 0
    exact(arrays["loaded_control"], expected_loads)
    exact(arrays["selected_exponent"], expected_ell)
    exact(arrays["final_fp32"], accumulator)
    # Independent byte concatenation, including the stale fourth word.
    final_bank = np.empty((panels, 4, 128), dtype=np.uint32)
    controls = np.empty((panels, 16), dtype=np.uint8)
    for panel in range(panels):
        if compress[panel]:
            q = normalized[:, panel].astype(np.int64)
            for lane in range(128):
                octets = b"".join(
                    int(q[row, lane]).to_bytes(3, "little", signed=True)
                    for row in range(4)
                )
                final_bank[panel, :3, lane] = np.frombuffer(octets, dtype="<u4")
            final_bank[panel, 3] = stale_tail[panel]
        else:
            final_bank[panel] = vectors[:, panel].view(np.uint32)
        header = struct.pack(
            "<B4h7x", int(compress[panel]), *(int(x) for x in common[:, panel])
        )
        controls[panel] = np.frombuffer(header, dtype=np.uint8)
    exact(arrays["final_bank_words"], final_bank)
    exact(arrays["final_control"], controls)
    feedback_words = int(expected_reads.sum() + expected_words[:-1].sum())
    controls_count = 2 * (groups - 1) * panels
    expected = dict(
        intermediate_quads=(groups - 1) * panels,
        intermediate_raw_quads=int((expected_words[:-1] == 4).sum()),
        intermediate_compressed_quads=int((expected_words[:-1] == 3).sum()),
        baseline_feedback_data_words=8 * (groups - 1) * panels,
        actual_feedback_data_words=feedback_words,
        feedback_control_records=controls_count,
        baseline_feedback_bytes=8 * (groups - 1) * panels * 512,
        feedback_bytes_by_control_access={
            name: feedback_words * 512 + controls_count * size
            for name, size in (
                ("control16", 16),
                ("control64", 64),
                ("control512", 512),
            )
        },
        reserved_fp32_data_bytes=panels * 2048,
        reserved_control_bytes=panels * 16,
        proposed_full_quad_staging_bytes=2048,
        relocation_bytes=0,
        near_core_retention_final_output_bytes=4 * columns * 4,
        near_core_retention_feedback_sram_bytes=0,
        fp32_vector_additions=4 * groups * panels,
    )
    for key, value in expected.items():
        if record[key] != value:
            raise ValueError("feedback count or strong baseline mismatch: " + key)
    return groups * panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "array_evidence_audit.py", "experiment_evidence.py")
    )
    evidence, sha = read_report(args.evidence)
    if evidence["experiments"]["dirty"]:
        raise ValueError("clean immutable producer source required")
    for name, expected in evidence["source_sha256"].items():
        if Path(name).name != name:
            raise ValueError("invalid source filename")
        content = subprocess.check_output(
            ["git", "show", evidence["experiments"]["commit"] + ":scripts/" + name],
            cwd=ROOT,
        )
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("producer source hash differs from its Git object")
    parent, parent_sha = read_report(args.parent)
    if evidence["parent_report_sha256"] != parent_sha:
        raise ValueError("parent report identity differs")
    weights = {record["key"]: record for record in parent["weights"]}
    cases = {(r["call"], r["rounding"], r["control"]): r for r in evidence["calls"]}
    expected_cases = {
        (i, r, c)
        for i in range(len(parent["calls"]))
        for r in ("rne", "sr16")
        for c in ("original", "nonbinary-rescale-stress")
    }
    if set(cases) != expected_cases or len(cases) != len(evidence["calls"]):
        raise ValueError("missing, extra or duplicated experiment case")
    prefixes = 0
    for index, call in enumerate(parent["calls"]):
        with load_arrays(args.parent, weights[call["checkpoint_key"]]) as data:
            weight_exponent, bias = data["weight_exponents"], data["bias"]
        with load_arrays(args.parent, call) as source:
            fraction, exponent = np.frexp(source["source_scales"])
            if not (fraction == 0.5).all():
                raise ValueError("nonbinary parent scale")
            exponents = (exponent - 1)[:, :, None] + weight_exponent[None]
            for rounding in ("rne", "sr16"):
                for control in ("original", "nonbinary-rescale-stress"):
                    record = cases[index, rounding, control]
                    if record["parent_arrays_sha256"] != call["arrays_sha256"]:
                        raise ValueError("case parent container identity differs")
                    scaled = source[rounding + "_scaled_partials"]
                    if control != "original":
                        scaled = scaled * np.float32(1.1)
                    with load_arrays(args.evidence, record) as arrays:
                        prefixes += check_record(record, arrays, scaled, exponents)
                        if control == "original":
                            exact(
                                arrays["final_fp32"], source[rounding + "_partial_fp32"]
                            )
                            exact(
                                round_bf16(arrays["final_fp32"] + bias),
                                source[rounding + "_partial_bf16"],
                            )
        print("Independently checked", index, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    save_report(
        args.output / "report.json",
        dict(
            status="complete",
            scope=__doc__,
            **provenance,
            evidence_report_sha256=sha,
            cases=len(cases),
            independently_checked_prefix_slabs=prefixes,
            independently_checked_final_banks=len(cases),
        ),
    )


if __name__ == "__main__":
    main()
