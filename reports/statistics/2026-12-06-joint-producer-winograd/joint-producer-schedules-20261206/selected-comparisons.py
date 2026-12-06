"""Recompute the disclosed example selection; no model inputs or energy prices."""
import json
from pathlib import Path

source = json.loads(Path("results/joint-producer-schedules-20261206/report.json").read_text())
raw = json.loads(Path(source["raw_schedules"]).read_text())
for key in dict.fromkeys(p["shape_key"] for p in source["profiles"]):
    def selected(data, frontend=None, padded=None):
        rows = [r for p in data["profiles"]
                if p["shape_key"] == key and p["line_bytes"] == 0
                and p["policy"]["source"] == "retained"
                and p["policy"]["loop"] == "cohort"
                and p["policy"]["weights"] == "padded"
                and p["policy"]["cache"] == "mru"
                and (frontend is None or p["policy"]["frontend"] == frontend)
                and (padded is None or p["padded_source"] == padded)
                for r in p["frontier"]]
        return min(rows, key=lambda r: (r["array_context_activations"],
                                       r["general_source_bytes"],
                                       r["general_weight_code_bytes"]))
    old = selected(raw)
    new = selected(source, padded=True)
    print(json.dumps(dict(shape=key,
        raw_column_cohorts=selected(raw,"column")["cohorts"],
        raw_stream_cohorts=selected(raw,"stream")["cohorts"],
        producer_padded_cohorts=new["cohorts"],
        producer_compact_cohorts=selected(source,padded=False)["cohorts"],
        raw_contexts=old["array_context_activations"],
        producer_contexts=new["array_context_activations"],
        raw_weight_fetches=old["weight_fetches"],
        producer_weight_fetches=new["weight_fetches"],
        raw_source_bytes=old["general_source_bytes"],
        producer_source_bytes=new["general_source_bytes"],
        producer_prepass_source_io=new["prepass_general_source_io_bytes"],
        producer_fused_source_io=new["fused_arrival_general_source_io_bytes"],
        raw_store_and_reads=old["general_source_bytes"]+new["source_bf16_whole_layer_payload_bytes"],
        producer_max_digit_vectors=new["maximum_digit_vectors"],
        raw_dense_vectors=old["dense_input_vectors"],
        producer_tile=new["tile_windows"],producer_slots=new["cache_slots"])))
