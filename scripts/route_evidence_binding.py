"""Bind quality evidence to a source version, recipe, receiver, and deadline."""

import argparse
from dataclasses import dataclass, replace
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from array_evidence_audit import round_bf16
from compare_attention_joint_decision import State, successors
from compare_attention_late_reader import INGRESS, PROFILES
from compare_attention_static_guards import preparation
from graph_route_decision import Contract, Witness, select
from sana_residual_bank_last_read import PANELS, ROOT, WORD, calendars, panel_arrays


REPORTS = ROOT / "reports/statistics"
SDXL = REPORTS / "2026-12-20-sdxl-banked-reconstruction/result.json"
WORDS = REPORTS / "2026-12-20-normalization-state-words"
PREFETCH = REPORTS / "2026-12-20-attention-common-panel-prefetch/split-refusal.json"
PREFETCH_CONTEXT = PREFETCH.with_name("split.json")
GUARDS = REPORTS / "2026-12-20-attention-static-guards/result.json.gz"
SANA = REPORTS / "2026-12-20-sana-residual-bank-last-read/result.json"
CAPTURE = REPORTS / "2026-12-02-sana-causal-projection-risk/sana-projection-capture-20261202"
CHECKS = ("source", "recipe", "scope", "time")


@dataclass(frozen=True)
class Binding:
    source: tuple
    recipe: tuple
    scope: tuple


@dataclass(frozen=True)
class Proof:
    binding: Binding
    ready: int


def verify(required, proof, deadline, *, omit=None):
    predicates = {
        "source": required.source == proof.binding.source,
        "recipe": required.recipe == proof.binding.recipe,
        "scope": required.scope == proof.binding.scope,
        "time": proof.ready <= deadline,
    }
    assert tuple(predicates) == CHECKS
    return [key for key, valid in predicates.items() if not valid and key != omit]


def sdxl(archive, measured):
    assert measured["cases"]["saved_fp32"]["operand"]["changed"] == 0
    assert measured["cases"]["other_tile"]["operand"]["changed"] > 0
    assert measured["cases"]["omit_norm_bf16"]["operand"]["changed"] > 0
    # The source identifier records the actual trace allocation and the
    # group width. Frame/batch identity would be part of a dynamic record.
    source = ("sdxl", 160, 103, 32, 16, "same_input_version")
    recipe = ("spatial_GN", "FP32_mean_inv", "BF16", "SiLU", "BF16")
    fixture = Binding(source, recipe, ("controlled_GroupNorm", "fixture"))
    native = replace(fixture, scope=("SDXL", "native_operands"))
    rows = []
    for dma in (32, 128):
        for quota in (128 * 1024, 512 * 1024):
            static = [row for row in archive["static"][str(dma)] if row["reserved"] <= quota]
            trial = min((row for row in archive["alternatives"][str(dma)] if row["reserved"] <= quota
                         and row["mode"] == "rematerialize-fused"), key=lambda row: row["finish"])
            incumbent = min(static, key=lambda row: (row["finish"], row["before_fence"], row["reserved"]))
            cap = dict(argument=2**21, result=2**21, persistent=quota)

            def witness(row, label, tick):
                return Witness((label,), dict(argument=row["argument_peak"], result=row["result_peak"],
                                              persistent=row["reserved"]),
                               dict(conv1=row["conv1"], fence=row["before_fence"], final=row["finish"]), tick, 0)

            old = witness(incumbent, "static", 0)
            contract = Contract(cap, old.outputs, 0)
            candidate = witness(trial, "fused", 0)
            conditional = select(old, [candidate] if not verify(fixture, Proof(fixture, 0), 0) else [], contract)
            actual = select(old, [candidate] if not verify(native, Proof(fixture, 0), 0) else [], contract)
            rows.append(dict(dma=dma, persistent=quota, conditional=conditional.identity[0],
                             deployment=actual.identity[0], static=old.outputs, candidate=candidate.outputs,
                             unavailable=verify(native, Proof(fixture, 0), 0)))
    return rows


def ltx(measured):
    out = []
    for rec in measured["records"]:
        # IDs refer to the preserved cut and its own position/statistics
        # array, not those of the next row in the same capture.
        source = ("LTX", rec["resolution"], rec["cut"], "current_position_inverse_RMS")
        recipe = ("RMS", "FP32_inverse", "BF16", "affine_multiply_BF16", "affine_add_BF16", "SiLU_BF16")
        target = Binding(source, recipe, ("captured_LTX", rec["resolution"], rec["cut"]))
        variants = dict(
            saved_fp32=target,
            other_position=replace(target, source=(*source[:-1], "next_position_inverse_RMS")),
            omit_rms_bf16=replace(target, recipe=tuple(x for x in recipe if x != "BF16")),
            fuse_affine=replace(target, recipe=(*recipe[:3], "fused_affine_BF16", recipe[-1])),
            saved_bf16=replace(target, recipe=(recipe[0], "BF16_inverse", *recipe[2:])),
        )
        decisions = {}
        for label, supplied in variants.items():
            lost = verify(target, Proof(supplied, 0), 0)
            changed = rec["cases"][label]["changed"]
            assert (changed > 0) == bool(lost)
            decisions[label] = dict(changed=changed, rejected=lost,
                                    admitted_if_omitted=[k for k in lost if not verify(target, Proof(supplied, 0), 0, omit=k)])
        out.append(dict(resolution=rec["resolution"], cut=rec["cut"], decisions=decisions))
    return out


def packets(value):
    return tuple(tuple(item) if isinstance(item, list) else item for item in value)


def attention(refusal, context, archive):
    name, lead, capacity, source = next(p for p in PROFILES if p[0] == refusal["layout"])
    assert name == "late_exact_split_fast" and capacity == context["capacity"]
    fast = tuple(tuple(packets(p) for p in row) for row in context["fast"])
    paths = [tuple(packets(v) for v in row) for row in archive["split"]["paths"]]
    record = refusal["relaxations"]["speculative"]
    slow = tuple(paths[i] for i in record["fallback"])
    first, second, prefix = record["schedule"]
    assert second[0] == refusal["deadline"] == refusal["new_static"]["outcome"][0]
    assert [*prefix, *second[2]] == refusal["new_static"]["outcome"][2]
    panel = packets(record["panel"])
    state = State(matrix=-4, resident=panel, prepared=preparation(lead, panel))
    spans = []
    for item in prefix:
        action = packets(item)
        options = dict(lookahead=True, panels={action[1]} if action[0] == "F" else None)
        available = dict(successors(slow, state, 4, capacity, 0, 1029, INGRESS, source, **options))
        following = available[action]
        if action[0] == "F":
            spans.append((state.prepared, following.prepared))
        state = following
    occupied, = spans
    release = refusal["observation"]
    assert occupied[0] <= release < occupied[1] == state.prepared
    # Anchor the quality token to the observed two-row P/V data and to
    # the candidate recipe, not to the unrelated post-prefetch resident.
    binding = Binding(("attention", "case18", "both_probability_rows"),
                      (fast, "exact_late_probability"), ("archived_split_model",))
    peak = max(first[1], second[1])
    descriptor = 32
    charged = ((peak + descriptor - 1) // descriptor + 1) * descriptor
    cap = Contract(dict(source=capacity), dict(final=refusal["deadline"], refusal=refusal["deadline"]), occupied[1])
    old = Witness(("static",), dict(source=refusal["new_static"]["outcome"][1]),
                  dict(final=refusal["deadline"], refusal=refusal["deadline"]), 0, 0)
    cases = {}
    for mode, ready, budget in (("static_binding", release, peak),
                                ("one_beat_sideband", release + 1, charged),
                                ("occupied_link", occupied[1] + 1, charged)):
        proof = Proof(binding, ready)
        witness = Witness(("conditional",), dict(source=budget), dict(final=first[0], refusal=second[0]), ready, 0)
        checks = verify(binding, proof, occupied[1])
        selected = select(old, [witness] if not checks else [], cap)
        cases[mode] = dict(ready=ready, bytes=budget, route=selected.identity[0], rejected=checks)
    return dict(observation=release, atomic_fetch=occupied, descriptor_bytes=descriptor,
                cap=capacity, static=old.outputs, candidate=first[0], cases=cases)


def sana(archive):
    plans = [p for p in archive["plans"] if p["banks"] == 2 and p["interval"] == 1 and p["drains"]
             and p["queue_limit"] == 2 and p["feasible"]]

    def footprint(row):
        return sum(row["per_bank_bytes"]) + row["pending_vector_bytes"] + 2 * WORD

    def choose(rows):
        return min(rows, key=lambda r: (r["ticks"], footprint(r)), default=None)

    alias = choose(row for row in plans if row["alias"])
    separate = choose(row for row in plans if not row["alias"])
    assert alias["ticks"] == separate["ticks"] == 32
    assert (footprint(alias), footprint(separate)) == (5632, 10240)
    shp = (alias["input_striping"], alias["output_striping"], alias["output_phase"])
    unchanged = calendars(2, shp, True, 1, True, alias["stages"], 2)
    assert json.loads(json.dumps(unchanged)) == alias

    native = gzip.decompress((CAPTURE / "report.json.gz").read_bytes())
    original, projected, gate = panel_arrays(CAPTURE, json.loads(native)["calls"][0])
    residual = round_bf16(original + round_bf16(projected * gate))
    rows = []
    for panel in (0, PANELS - 1, 2 * PANELS - 1):
        write = next(t for t, events in enumerate(alias["events"]) if ["write", panel] in events)
        actual = residual[panel // PANELS, panel % PANELS]
        expected = original[panel // PANELS, panel % PANELS]
        changed = int(np.count_nonzero(actual.view(np.uint32) != expected.view(np.uint32)))
        assert changed
        for release in (write, write + 1):
            trials = []
            for aliasing, staging, incoming, outgoing, phase in product(
                (False, True), (1, 2), ("same", "panel", "stream"), ("same", "panel", "stream"), (0, 1)
            ):
                if aliasing and (incoming != outgoing or phase):
                    continue
                trial = calendars(2, (incoming, outgoing, phase), aliasing, 1, True, staging, 2,
                                  optional_skip_read=(panel, release))
                if trial["feasible"]:
                    read_tick = next(t for t, events in enumerate(trial["events"]) if ("late_skip", panel) in events)
                    replacement = next(t for t, events in enumerate(trial["events"]) if ("write", panel) in events)
                    assert read_tick >= release and (not aliasing or read_tick < replacement)
                    trials.append(trial)
            def completion(allowed):
                winner = choose(allowed)
                return dict(ticks=winner["ticks"], bytes=footprint(winner)) if winner is not None else None
            rows.append(dict(panel=panel, original_write=write, extra_reader_release=release, stale_words=changed,
                             original_acknowledgement_is_safe=False,
                             alias=completion(row for row in trials if row["alias"] and footprint(row) <= 5632),
                             separate=completion(row for row in trials if not row["alias"]),
                             same_budget_at_original_deadline=any(row["ticks"] <= 32 and footprint(row) <= 5632
                                                                  for row in trials)))
    return dict(original_alias=footprint(alias), original_separate=footprint(separate), cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = {}
    def read(path):
        raw = path.read_bytes()
        sources[str(path.relative_to(ROOT))] = sha256(raw).hexdigest()
        return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)

    evidence = dict(sdxl=sdxl(read(SDXL), read(WORDS / "result-sdxl.json")),
                    ltx=ltx(read(WORDS / "result-ltx.json")),
                    attention=attention(read(PREFETCH), read(PREFETCH_CONTEXT), read(GUARDS)), sana=sana(read(SANA)))
    args.output.write_text(json.dumps(dict(status="complete", inputs=sources, **evidence), indent=2) + "\n")


if __name__ == "__main__":
    main()
