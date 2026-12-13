"""Four legitimate histories and a source-only post-divergence certificate."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np

from experiment_evidence import save_report, source_provenance
from relational_rejoin_arithmetic import (PROGRAM, RECIPES, candidate, ordered,
    output_enclosures, prepare, source_enclosure, weights)
from semantic_join_certificates import bf16, encode, observer_update


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("relational_rejoin_arithmetic.py", "probe_relational_rejoin.py",
    "audit_relational_rejoin.py", "native_join_arithmetic.py", "semantic_join_certificates.py",
    "bf16_observation_contract.py", "semantic_join_oracle.py", "experiment_evidence.py",
    "array_evidence_audit.py")
TRACES = ("A-H", "A-C", "B-H", "B-C")
BOUND_KEYS = ("negative", "positive", "error", "source_sum", "reference_sum", "gamma_h", "gamma_c",
    "underflow_h", "underflow_c", "round_h", "round_c", "round_total", "admission_h", "admission_c",
    "symmetric_radius")


def initial():
    source = np.zeros((1, 128), dtype=np.float32)
    source[0, [0, 1, 4, 5, 6]] = [8, 2**-22, -8, 2, 2**-7]
    return source


def word16(value):
    return int(np.asarray(value, dtype=np.float32).view(np.uint32)) >> 16


def encoded_endpoints(low, high):
    result = []
    for bits in (4, 8):
        cl, hl, rl = encode(low, bits)
        cu, hu, ru = encode(high, bits)
        if not np.array_equal(hl, hu):
            raise ValueError("a nonconstant scale header needs a different range contract")
        result.append(dict(low=rl, high=ru, code_low=cl, code_high=cu, header=hl))
    return result


class ReferenceBox:
    """No H kernel, diagnostic tensor or reference state enters this interface."""
    def __init__(self):
        self.low = self.high = initial()
        self.state_low = self.state_high = np.float32(1)
        self.mode_mask = 1
        self.low_min = self.low_max = 0

    def step(self, source, raw, bounds):
        lower, upper, symmetric_low, symmetric_high = output_enclosures(raw, bounds)
        bl, bu = bf16(lower), bf16(upper)
        minimum = np.where((bl <= 0) & (bu >= 0), 0, np.minimum(np.abs(bl), np.abs(bu)))
        a_low, a_high = minimum.max(), np.maximum(np.abs(bl), np.abs(bu)).max()
        next_modes = set()
        next_low, next_high = [], []
        for mode in (0, 1):
            if self.mode_mask & (1 << mode):
                sl, ql = observer_update(a_low, state=self.state_low, mode=mode)
                su, qu = observer_update(a_high, state=self.state_high, mode=mode)
                next_low.append(float(sl))
                next_high.append(float(su))
                next_modes.update(range(int(ql), int(qu) + 1))
        self.state_low, self.state_high = np.float32(min(next_low)), np.float32(max(next_high))
        self.mode_mask = sum(1 << q for q in next_modes)
        self.low_min += int(next_modes == {0})
        self.low_max += int(0 in next_modes)
        encodings = encoded_endpoints(bl, bu)
        chosen = [encodings[q] for q in sorted(next_modes)]
        self.low = np.minimum.reduce([item["low"] for item in chosen])
        self.high = np.maximum.reduce([item["high"] for item in chosen])
        symmetric = encoded_endpoints(bf16(symmetric_low), bf16(symmetric_high))
        sym_chosen = [symmetric[q] for q in sorted(next_modes)]
        sym_low = np.minimum.reduce([item["low"] for item in sym_chosen])
        sym_high = np.maximum.reduce([item["high"] for item in sym_chosen])
        return dict(lower=lower, upper=upper, symmetric_low=symmetric_low, symmetric_high=symmetric_high,
                    bf16_low=bl, bf16_high=bu, output_low=self.low, output_high=self.high,
                    state_low=self.state_low, state_high=self.state_high, mode_mask=self.mode_mask,
                    low_min=self.low_min, low_max=self.low_max, encodings=encodings,
                    data_join=bool(np.array_equal(self.low, self.high)),
                    symmetric_join=bool(np.array_equal(sym_low, sym_high)))


def containers():
    arrays = {name: np.zeros((4, 7, 128), dtype=np.uint32) for name in
              ("input", "raw", "converted", "reconstructed")}
    arrays["codes"] = np.zeros((4, 7, 128), dtype=np.int16)
    for name in ("state",):
        arrays[name] = np.zeros((4, 7), dtype=np.uint16)
    for name in ("mode", "bits"):
        arrays[name] = np.zeros((4, 7), dtype=np.uint8)
    arrays["header"] = np.zeros((4, 7), dtype=np.int16)
    for name in ("candidate_input", "candidate_raw", "candidate_reconstructed", "input_low", "input_high",
                 "lower", "upper", "symmetric_low", "symmetric_high", "bf16_low", "bf16_high",
                 "output_low", "output_high"):
        arrays["active_" + name] = np.zeros((7, 128), dtype=np.uint32)
    for name in BOUND_KEYS:
        arrays["bound_" + name] = np.zeros(7, dtype=np.uint32)
    for name in ("state_low", "state_high"):
        arrays["active_" + name] = np.zeros(7, dtype=np.uint16)
    for name in ("mode_mask", "low_min", "low_max"):
        arrays["active_" + name] = np.zeros(7, dtype=np.uint8)
    for name in ("data_join", "symmetric_join"):
        arrays["active_" + name] = np.zeros(7, dtype=np.bool_)
    for name in ("code_low", "code_high"):
        arrays["active_" + name] = np.zeros((7, 2, 128), dtype=np.int16)
    arrays["active_encoding_header"] = np.zeros((7, 2), dtype=np.int16)
    return arrays


def run(output):
    output.resolve().relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, status="running", provenance=source_provenance(ROOT, SOURCES),
        python=platform.python_version(), numpy=np.__version__, traces=TRACES, program=PROGRAM,
        geometry=dict(M=1, K=128, N=128, matrix_operands="BF16", mode="output-storage-only"),
        contract=dict(rounding="unfused-rne-gradual", raw_fanout=False, mode_dependent_weights=False,
                      observer="bf16-after-conversion", scale="current-maximum"),
        recipes=[dict(id=r.identifier, name=r.name, first=word16(r.first_weight),
                      other=word16(r.other_weight), bias=word16(r.bias)) for r in RECIPES],
        score=dict(common_gemm_instructions=7, observer_updates_adaptive=7, observer_updates_fixed=0,
                   header_entries=7, reference_difference_interval=["kappa+7*o-5*w", "kappa+7*o-4*w"],
                   symbolic_prices=True, hardware_energy=False),
        software=dict(active_candidate_calls=0, active_reference_calls=0,
                      prepared_weight_entries=6 * 128 * 128,
                      prepared_descriptor_payload_bytes=(6 * 3 * 128 + 6) * 4,
                      live_summary_products=0, note="partial instrumented work, not runtime or hardware energy"),
        completed_active=[], completed_truth=[], runs=[],
        claims=dict(neural_model=False, novelty=False, practical_speedup=False, target_energy=False))
    arrays = containers()
    save_report(output / "report.json", report)
    matrices = [weights(recipe) for recipe in RECIPES]
    descriptors = [prepare(w, r.bias) for w, r in zip(matrices, RECIPES, strict=True)]
    try:
        # Active analysis is completed FIRST; H truth cannot drive this path.
        box = ReferenceBox()
        source, state, mode = initial(), np.float32(1), 0
        for step, recipe_id in enumerate(PROGRAM):
            recipe, matrix, descriptor = RECIPES[recipe_id], matrices[recipe_id], descriptors[recipe_id]
            arrays["active_input_low"][step] = box.low.view(np.uint32)[0]
            arrays["active_input_high"][step] = box.high.view(np.uint32)[0]
            arrays["active_candidate_input"][step] = source.view(np.uint32)[0]
            bounds = source_enclosure(source, box.low, box.high, descriptor, biased=bool(recipe.bias))
            raw = candidate(source, matrix, recipe.bias)
            result = box.step(source, raw, bounds)
            state, mode = observer_update(np.abs(bf16(raw)).max(), state=state, mode=int(mode))
            _, _, decoded = encode(bf16(raw), 4 if mode == 0 else 8)
            arrays["active_candidate_raw"][step] = raw.view(np.uint32)[0]
            arrays["active_candidate_reconstructed"][step] = decoded.view(np.uint32)[0]
            for name in ("lower", "upper", "symmetric_low", "symmetric_high", "bf16_low", "bf16_high",
                         "output_low", "output_high"):
                arrays["active_" + name][step] = result[name].view(np.uint32)[0]
            for name in BOUND_KEYS:
                arrays["bound_" + name][step] = int(np.asarray(bounds[name]).view(np.uint32))
            for name in ("state_low", "state_high"):
                arrays["active_" + name][step] = word16(result[name])
            for name in ("mode_mask", "low_min", "low_max", "data_join", "symmetric_join"):
                arrays["active_" + name][step] = result[name]
            for q, encoding in enumerate(result["encodings"]):
                for name in ("code_low", "code_high"):
                    arrays["active_" + name][step, q] = encoding[name][0]
                arrays["active_encoding_header"][step, q] = encoding["header"][0]
            report["software"]["active_candidate_calls"] += 1
            report["software"]["live_summary_products"] += 6 * 128
            report["completed_active"].append(step)
            source = decoded.copy()
        for ti, trace in enumerate(TRACES):
            source, state, mode = initial(), np.float32(1), 0
            payload = 0
            for step, recipe_id in enumerate(PROGRAM):
                recipe = RECIPES[recipe_id]
                arrays["input"][ti, step] = source.view(np.uint32)[0]
                raw = (ordered if ti in (0, 2) else candidate)(source, matrices[recipe_id], recipe.bias)
                converted = bf16(raw)
                if ti < 2:
                    state, mode = observer_update(np.abs(converted).max(), state=state, mode=int(mode))
                    bits = 4 if mode == 0 else 8
                else:
                    state, mode, bits = np.float32(0), 1, 8
                codes, header, decoded = encode(converted, bits)
                for name, value in (("raw", raw), ("converted", converted), ("reconstructed", decoded)):
                    arrays[name][ti, step] = value.view(np.uint32)[0]
                arrays["codes"][ti, step], arrays["header"][ti, step] = codes[0], header[0]
                arrays["state"][ti, step] = word16(state)
                arrays["mode"][ti, step], arrays["bits"][ti, step] = mode, bits
                payload += 128 * bits
                report["completed_truth"].append([ti, step])
                source = decoded.copy()
            report["runs"].append(dict(trace=trace, gemm_instructions=7, code_payload_bits=payload,
                                       low_modes=int((arrays["bits"][ti] == 4).sum())))
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        np.savez_compressed(output / "traces.npz", **arrays)
        data = (output / "traces.npz").read_bytes()
        report["arrays"] = dict(name="traces.npz", bytes=len(data), sha256=sha256(data).hexdigest())
        save_report(output / "report.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
