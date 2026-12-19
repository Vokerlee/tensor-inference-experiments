"""Price a phased SANA residual-to-QKV route on the original shared ports."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from residual_k_service_calendar import PRIORITIES, Projection, Shape
from residual_layer_placement import ARGUMENT_CAPACITY, BANK_WORD, GLOBAL_CAPACITY, RHS_BLOCK, ceil_div
from sana_ordered_consumer import (
    CAPACITY, INPUT, REPORTS, TIMED, ConsumerCalendar, baseline_calendar,
)


REPORT = REPORTS / "2026-12-20-sana-native-receiver"
CAPTURE = REPORTS / "2026-12-02-sana-causal-projection-risk" / "sana-projection-capture-20261202"
ROW_TILE = 128
QUOTAS = (2, 16, 128)


class NativeBridge(Projection):
    """Preserve raw residual rows for the next skip, and stage normalized rows."""

    def __init__(self, shape, plan, calendar, eager):
        super().__init__(shape, plan, calendar)
        self.eager = eager
        self.exports = []
        self.prepared = []
        self.row_bytes = self.shape.panels * BANK_WORD
        self.norm_ticks = 5 * self.shape.panels + 4

    def drain(self, row, backing):
        assert row == len(self.exports)
        read = super().drain(row, backing)
        ready = self.retired_rows[row]
        quota = self.cal.quota
        if row >= quota:
            self.cal.tasks[read][3].append(self.cal.slots[row - quota][1])
        raw = ready if backing else self.cal.add("dma", self.row_bytes, "bridge_raw_store", ready)
        self.exports.append(raw)
        if self.eager:
            consumed = self.normalize(raw)
            self.prepared.append(consumed)
        else:
            consumed = raw
        self.cal.slots.append((read, consumed))

    def normalize(self, ready):
        norm = self.cal.add("vector", 0, "layernorm_and_modulation", ready, ticks=self.norm_ticks)
        return self.cal.add("dma", self.row_bytes, "bridge_norm_store", norm)


def make_receiver_geometry(config, shape):
    heads, head_dim = (config[field] for field in ("num_attention_heads", "attention_head_dim"))
    width = heads * head_dim
    assert width == shape.n and config["qk_norm"] == "rms_norm_across_heads"
    assert width % 128 == 0 and shape.rows % ROW_TILE == 0
    return dict(rows=shape.rows, width=width, panels=width // 128, heads=heads, head_dim=head_dim)


def phased_tail(shape, geometry, profile):
    """Feasible serialized weights-major plan, common to all bridge layouts."""
    panels = geometry["panels"]
    row_bytes = panels * BANK_WORD
    activation_bytes = shape.rows * row_bytes
    rhs_panel_bytes = panels * RHS_BLOCK
    rhs_panels = 3 * panels
    panel_group = (ARGUMENT_CAPACITY - ROW_TILE * row_bytes) // rhs_panel_bytes
    assert panel_group > 0
    resident_args = panel_group * rhs_panel_bytes + ROW_TILE * row_bytes
    dma = profile["dma_B_per_tick"]
    result = profile["result_B_per_tick"]
    rhs = profile["rhs_B_per_tick"]
    groups = ceil_div(rhs_panels, panel_group)
    programs = (shape.rows // ROW_TILE) * rhs_panels * panels
    qkv_issue = shape.rows * rhs_panels * panels

    # Load weights once per output group, reread the normalized backing for
    # each group, and hold one N128 output tile until its K loop completes.
    qkv_port = ceil_div(groups * activation_bytes + rhs_panels * rhs_panel_bytes
                        + 3 * activation_bytes, dma)
    qkv_return_cast = ceil_div(shape.rows * rhs_panels * (2 * BANK_WORD), result) + shape.rows * rhs_panels
    qkv_program = programs * ceil_div(RHS_BLOCK, rhs)

    # Q and K are normalized across the whole row before ReLU. Keep FP32
    # export space so this model does not require narrowing the score inputs.
    activation_port = ceil_div(2 * activation_bytes + 4 * activation_bytes, dma)
    activation_vector = shape.rows * 2 * (4 * panels + 4)
    phases = dict(qkv_dma=qkv_port, qkv_matrix=qkv_issue, qkv_program=qkv_program,
                  qkv_return_cast=qkv_return_cast, qk_dma=activation_port, qk_vector=activation_vector)
    live_backing = 9 * activation_bytes + rhs_panels * rhs_panel_bytes + shape.lhs + shape.rhs + shape.output
    assert resident_args <= ARGUMENT_CAPACITY and ROW_TILE * 2 * BANK_WORD <= CAPACITY
    assert live_backing < GLOBAL_CAPACITY
    return dict(phases=phases, ticks=sum(phases.values()), resident_args=resident_args,
                panel_group=panel_group, live_backing_conservative=live_backing)


def launch_bridge(shape, plan, comparison, profile, quota, eager):
    profile_rates = tuple(profile[key] for key in ("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"))
    cal = ConsumerCalendar(*profile_rates, quota)
    projection = NativeBridge(shape, plan, cal, eager)
    projection.build()
    assert len(projection.exports) == shape.rows
    original_bytes = {
        key: value for key, value in cal.bytes.items() if not key.startswith("bridge_")
        and key != "layernorm_and_modulation"
    }
    assert original_bytes == comparison["bytes"]
    if not eager:
        # Strict phase: normalized backing is produced after the complete
        # residual export. A row is consumed before loading the next row.
        previous = cal.join(*range(len(cal.tasks)))
        for raw in projection.exports:
            loaded = cal.add("dma", projection.row_bytes, "bridge_raw_reload", previous, raw)
            previous = projection.normalize(loaded)
    assert cal.bytes["bridge_norm_store"] == shape.output
    assert cal.bytes["bridge_raw_store"] == (0 if plan["order"] == "panel_backing" else shape.output)
    assert cal.bytes["bridge_raw_reload"] == (0 if eager else shape.output)
    reserved = plan["result_bytes"] + quota * projection.row_bytes
    assert reserved <= CAPACITY
    results = []
    for policy in PRIORITIES:
        row = cal.simulate(policy)
        results.append(dict(**row, peak_slots=cal.peak_slots))
    best = min(results, key=lambda row: (row["finish"], row["policy"]))
    return dict(order=plan["order"], quota=quota, eager=eager, result_bytes=reserved,
                ports_bytes={key: value for key, value in cal.bytes.items() if key.startswith("bridge_")},
                **best)


def execute():
    config_payload = (REPORT / "transformer-config.json").read_bytes()
    capture = json.loads(gzip.decompress((CAPTURE / "report.json.gz").read_bytes()))
    assert sha256(config_payload).hexdigest() == capture["checkpoint"]["files_sha256"]["transformer/config.json"]
    assert sha256((CAPTURE / "installed_sana_transformer.py").read_bytes()).hexdigest() == capture[
        "installed_transformer_sha256"
    ]
    timed_payload = TIMED.read_bytes()
    original = json.loads(timed_payload)
    input_payload = INPUT.read_bytes()
    assert sha256(input_payload).hexdigest() == original["parent_sha256"]
    source = json.loads(input_payload)
    control = next(row for row in source["results"]["sana"]
                   if row["core_vectors"] == ROW_TILE and row["dma_profile"] == "rolling_lhs")
    shape = Shape(**control["shape"])
    assert capture["calls"][0]["block_input_shape"] == [1, shape.rows, shape.n]
    geometry = make_receiver_geometry(json.loads(config_payload), shape)
    plans = {plan["order"]: plan for plan in original["plans"]}
    profiles = []
    for profile in original["results"]:
        comparisons = {item["order"]: item for item in profile["comparison"]}
        tail = phased_tail(shape, geometry, profile)
        bridges = []
        for order, plan in plans.items():
            baseline_calendar(shape, plan, comparisons[order], profile)
            for eager in (False, True):
                for quota in QUOTAS if eager else (2, 128):
                    bridges.append(launch_bridge(shape, plan, comparisons[order], profile, quota, eager))
        # A compulsory lower bound for variants on these original upstream
        # inventories. It excludes activation and output traffic of the receiver.
        dma = profile["dma_B_per_tick"]
        rhs_once = 3 * geometry["panels"]**2 * RHS_BLOCK
        rhs_floor = ceil_div(rhs_once, dma)
        qkv_issue = shape.rows * 3 * geometry["panels"]**2
        lower = {
            order: max(comparison["schedules"][0]["critical_path"],
                       comparison["schedules"][0]["service_by_resource"]["dma"] + rhs_floor,
                       comparison["schedules"][0]["service_by_resource"]["matrix"] + qkv_issue)
            for order, comparison in comparisons.items()
        }
        # Hold the bridge's compulsory exports and the receiver mapping
        # fixed, but allow arbitrary overlap in the lower bound.
        tail_dma = tail["phases"]["qkv_dma"] + tail["phases"]["qk_dma"]
        tail_matrix = tail["phases"]["qkv_matrix"] + tail["phases"]["qkv_program"]
        witness_ticks = min(row["finish"] + tail["ticks"] for row in bridges)
        fixed_transport_floor = {}
        for order, comparison in comparisons.items():
            service = comparison["schedules"][0]["service_by_resource"]
            bridge_dma = ceil_div(shape.output, dma) * (1 if order == "panel_backing" else 2)
            calendar_dma = service["dma"] + bridge_dma + tail_dma
            overall = max(calendar_dma, service["matrix"] + tail_matrix, lower[order])
            assert all(
                row["finish"] + tail["ticks"] >= overall
                for row in bridges if row["order"] == order
            )
            fixed_transport_floor[order] = dict(
                dma_ticks=calendar_dma, lower_ticks=overall,
                dma_bytes_to_match_witness=max(0, calendar_dma - witness_ticks) * dma,
            )
        profiles.append(dict(ports=profile["ports"], lower=lower, tail=tail, bridges=bridges,
                             witness_ticks=witness_ticks, fixed_transport_floor=fixed_transport_floor))

    return dict(status="complete", config_sha256=sha256(config_payload).hexdigest(),
                calendar_sha256=sha256(timed_payload).hexdigest(), geometry=geometry,
                score_shape=[geometry["heads"], geometry["head_dim"] + 1, geometry["head_dim"]],
                profiles=profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = execute()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for profile in output["profiles"]:
        best = min(profile["bridges"], key=lambda row: row["finish"])
        print(profile["ports"], profile["tail"]["ticks"], best["order"], best["finish"], flush=True)


if __name__ == "__main__":
    main()
