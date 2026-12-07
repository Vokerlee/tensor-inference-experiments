"""Summarize broadened scope without turning operation counts into chip energy."""

import hashlib
import json
from pathlib import Path
import shutil
import sys

CENTRAL = Path(__file__).resolve().parents[2]
ROOT = CENTRAL / "code/tensor-inference-experiments"
OPS = CENTRAL / ".research-local/autonomous-20261205"
DESTINATION = ROOT / "results/ordinary12-summary-20261207"
WORK = (
    "issued_vectors", "padded_vector_correction_steps", "rhs_row_read_bytes",
    "actual_encoding_values", "current_range_values", "source_header_logical_bytes",
    "source_sparse_count_and_entry_bytes", "scalar_inverse_additions",
)


def load(path):
    record = json.loads(path.read_text())
    assert record["status"] == "complete"
    return record


def identity(path):
    return dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def summarize(suffix):
    source = ROOT / f"results/cpu-sana-{suffix}-20261207/report.json"
    audit = ROOT / f"results/cpu-sana-scope-audit-{suffix}-20261207/report.json"
    record, checked = load(source), load(audit)
    assert checked["source_sha256_report"] == identity(source)["sha256"]
    cases = []
    for case in record["cases"][1:]:
        rows = case["layers"]
        work = {key: sum(row["work"].get(key, 0) for row in rows) for key in WORK}
        affine = case["mode"] == "zero-point8"
        aliases = {
            "offset_vectors": "correction_vectors" if affine else "offset_correction_vectors",
            "cached_sum_reads_bytes": "once_per_context_weight_sum_read_bytes" if affine else "offset_once_per_context_sum_read_bytes",
            "uncached_sum_reads_bytes": "uncached_weight_sum_read_bytes" if affine else "offset_uncached_sum_read_bytes",
        }
        work.update({name: sum(row["work"].get(key, 0) for row in rows) for name, key in aliases.items()})
        work["peak_prepared_weight_sum_bytes"] = max(row["work"].get("peak_prepared_weight_sum_bytes", 0) for row in rows)
        stages = {}
        for row in rows:
            stage = row["layer"].split(".")[1]
            entry = stages.setdefault(stage, dict(layers=0, issued_vectors=0, source_values=0, sparse_steps=0, offset_vectors=0))
            entry["layers"] += 1
            entry["issued_vectors"] += row["work"]["issued_vectors"]
            entry["source_values"] += row["work"].get("current_range_values", 0)
            entry["sparse_steps"] += row["work"].get("padded_vector_correction_steps", 0)
            entry["offset_vectors"] += row["work"].get(aliases["offset_vectors"], 0)
        cases.append(dict(mode=case["mode"], quality=case["quality"], output_identity=case["output_identity"], work=work, stages=stages))
    by_mode = {case["mode"]: case for case in cases}
    hybrid, expensive = by_mode["range-carry-s4-g1"], by_mode["adaptive9-s8"]
    saved = expensive["work"]["padded_vector_correction_steps"] - hybrid["work"]["padded_vector_correction_steps"]
    return dict(source=identity(source), audit=identity(audit),
        selected_layers=record["selected_layers"], selection=record["operator_selection"],
        baseline_scope_matches=record["baseline_scope_matches"], maximum_rss_kib=record["maximum_rss_kib"],
        audited={key: value for key, value in checked.items() if key.endswith("_checked")}, cases=cases,
        comparison=dict(sparse_steps_saved_vs_s8=saved,
            sparse_fraction_saved_vs_s8=saved / expensive["work"]["padded_vector_correction_steps"],
            offset_price_break_even_in_sparse_step_units=saved / hybrid["work"]["offset_vectors"],
            interpretation="Correction-only linear price discriminator; excludes encoder, source, ports, ordinary scales/inverse, cache setup, overlap and quality matching. Not energy or latency."))


def main():
    assert not DESTINATION.exists()
    DESTINATION.mkdir()
    scopes = [summarize(suffix) for suffix in ("default6-regression-128", "ordinary12-128", "ordinary12-256", "ordinary12-256-condition1")]
    scope = load(OPS / "ordinary12-scope-preflight.json")
    # Bind the derived MAC denominator to existing source profiles, without copying them.
    for row in scope["rows"]:
        path = CENTRAL / row["source"]
        assert identity(path)["sha256"] == row["source_sha256"]
        row["source"] = str(path.relative_to(ROOT))
    result = dict(status="complete", scopes=scopes, modeled_mac_scope=scope,
        limitations=["Three broadened complete cropped forwards on existing development inputs, not new prompts or FID.",
            "Old six-layer output identities are regression-checked, not reused as broader raw controls.",
            "Native INT8 target mode is proposed; CPU duration is not accelerator latency.",
            "Zero raw-post8 observer counters mean absent instrumentation, not free range observation.",
            "Logical source headers differ between controls and are not aligned physical SRAM traffic."])
    (DESTINATION / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    shutil.copyfile(__file__, DESTINATION / "summarize_ordinary12.py")
    for name in ("ordinary12-queue-state.json", "ordinary12-audit-state.json", "ordinary12-queue.log", "ordinary12-audit-queue.log", "ordinary12-final-tests.log"):
        shutil.copyfile(OPS / name, DESTINATION / name)
    for state_name in ("ordinary12-queue-state.json", "ordinary12-audit-state.json"):
        for job in load(OPS / state_name)["jobs"]:
            shutil.copyfile(OPS / job["log"], DESTINATION / job["log"])
    for row in scopes:
        print(row["source"]["path"], row["comparison"])
    sys.path.insert(0, str(ROOT / "scripts"))
    from archive_campaign_directories import create
    campaigns = [ROOT / row[key]["path"] for row in scopes for key in ("source", "audit")]
    campaigns = [path.parent for path in campaigns] + [DESTINATION]
    print(create(ROOT / "results", campaigns, ROOT / "reports/statistics/2026-12-07-ordinary12-decoder", hardlink_files=True))


if __name__ == "__main__":
    main()
