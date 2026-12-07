"""Bind fresh shared-source trajectories, strong controls and paid work."""

import hashlib
import json
from pathlib import Path
import shutil
import sys

CENTRAL = Path(__file__).resolve().parents[2]
ROOT = CENTRAL / "code/tensor-inference-experiments"
OPS = CENTRAL / ".research-local/autonomous-20261205"
WORK = (
    "issued_vectors", "padded_vector_correction_steps", "rhs_row_read_bytes",
    "actual_encoding_values", "current_range_values", "source_header_logical_bytes",
    "source_sparse_count_and_entry_bytes", "fp32_bit_decoded_values", "integer_query_values",
    "actual_carrier_container_bytes", "proposed_packed_carrier_bytes", "proposed_exponent_bytes",
    "source_fine_rows", "source_zero_high_fine_rows", "source_refined_rows",
)


def load(path):
    record = json.loads(path.read_text())
    assert record["status"] == "complete"
    return record


def identity(path):
    return dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def summarize(suffix):
    path = ROOT / f"results/cpu-sana-binary-{suffix}-20261207/report.json"
    audit_path = ROOT / f"results/cpu-sana-binary-audit-{suffix}-20261207/report.json"
    source, audit = load(path), load(audit_path)
    assert audit["source_sha256_report"] == identity(path)["sha256"]
    cases = []
    for case in source["cases"][1:]:
        rows = case["layers"]
        work = {key: sum(row["work"].get(key, 0) for row in rows) for key in WORK}
        affine = case["mode"] == "zero-point8"
        aliases = dict(offset_vectors="correction_vectors" if affine else "offset_correction_vectors",
            cached_sum_reads_bytes="once_per_context_weight_sum_read_bytes" if affine else "offset_once_per_context_sum_read_bytes",
            uncached_sum_reads_bytes="uncached_weight_sum_read_bytes" if affine else "offset_uncached_sum_read_bytes")
        work.update({name: sum(row["work"].get(key, 0) for row in rows) for name, key in aliases.items()})
        cases.append(dict(mode=case["mode"], quality=case["quality"], output_identity=case["output_identity"], work=work))
    by_mode = {case["mode"]: case for case in cases}
    old, new = by_mode["binary9-s4"], by_mode["binary9-s4-z0"]
    return dict(source=identity(path), audit=identity(audit_path), cases=cases,
        maximum_rss_kib=source["maximum_rss_kib"], selected_layers=source["selected_layers"],
        audited={key: value for key, value in audit.items() if key.endswith("_checked")},
        zero_high_comparison=dict(
            psnr_delta_db=new["quality"]["image_psnr_db"] - old["quality"]["image_psnr_db"],
            raw_mse_delta=new["quality"]["raw_mse"] - old["quality"]["raw_mse"],
            repair_steps_delta=new["work"]["padded_vector_correction_steps"] - old["work"]["padded_vector_correction_steps"],
            source_zero_high_fraction=new["work"]["source_zero_high_fine_rows"] / (new["work"]["current_range_values"] / 256)))


def main():
    scopes = [summarize(suffix) for suffix in ("128", "256", "256-condition1")]
    report = dict(status="complete", scopes=scopes,
        limitations=["Three complete changed cropped trajectories on prior development inputs, not new prompts/FID/1024 quality.",
            "Zero raw-post8 source observer counters are absent instrumentation, not a free hardware observer.",
            "FP32 decode, integer queries, logical headers and offset/sparse work have different physical costs.",
            "Carrier byte totals are allocation-visit sums, not peak live storage or physical memory traffic.",
            "Independent compact-row audits do not independently reconstruct source codes from hashes or rerun neural operations."])
    destination = ROOT / "results/binary-decoder-summary-20261207"
    destination.mkdir(exist_ok=False)
    (destination / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    shutil.copyfile(__file__, destination / "summarize_binary_decoder.py")
    for name in ("binary-decoder-queue-state.json", "binary-decoder-audit-state.json", "binary-decoder-queue-v2.log", "binary-decoder-audit-queue.log", "binary-decoder-final-tests-pass.log"):
        shutil.copyfile(OPS / name, destination / name)
    for state_name in ("binary-decoder-queue-state.json", "binary-decoder-audit-state.json"):
        for job in load(OPS / state_name)["jobs"]:
            shutil.copyfile(OPS / job["log"], destination / job["log"])
    sys.path.insert(0, str(ROOT / "scripts"))
    from archive_campaign_directories import create
    campaigns = [ROOT / row[key]["path"] for row in scopes for key in ("source", "audit")]
    print(create(ROOT / "results", [path.parent for path in campaigns] + [destination],
        ROOT / "reports/statistics/2026-12-07-binary-decoder", hardlink_files=True))
    for row in scopes:
        print(row["source"]["path"], row["zero_high_comparison"])


if __name__ == "__main__":
    main()
