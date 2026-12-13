"""Run both frozen feedback branches and six independent numerical histories."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np

from experiment_evidence import save_report, source_provenance
from semantic_join_certificates import bf16, encode, observer_update
from shadow_controller_state import (BASE_BYTES, CONTRACT, KNOWN_BYTES, UNKNOWN_BYTES,
                                     ShadowController)
from shadow_stream_arithmetic import (RECIPES, four_chain_candidate, initial_input, maximum,
                                      ordered_reference, program, weighted_allowance, word16)


ROOT = Path(__file__).resolve().parents[1]
BRANCHES = ("probe", "coalescence")
TRACES = ("H-adaptive", "C-unrepaired", "H-fixed8", "C-fixed8", "C-eager", "C-deferred")
SOURCES = ("shadow_stream_arithmetic.py", "shadow_controller_state.py",
           "probe_shadow_controller_stream.py", "audit_shadow_controller_stream.py",
           "native_join_arithmetic.py", "semantic_join_certificates.py",
           "semantic_join_oracle.py", "bf16_observation_contract.py",
           "experiment_evidence.py", "array_evidence_audit.py")


def arrays_for_run():
    result = {name: np.zeros((2, 6, 36, 128), dtype=np.uint32) for name in
              ("input", "raw", "emitted_raw", "converted", "reconstructed")}
    result["codes"] = np.zeros((2, 6, 36, 128), dtype=np.int16)
    for name in ("state", "interval_low", "interval_high"):
        result[name] = np.zeros((2, 6, 36), dtype=np.uint16)
    for name in ("mode", "bits"):
        result[name] = np.zeros((2, 6, 36), dtype=np.uint8)
    result["header"] = np.zeros((2, 6, 36), dtype=np.int16)
    for name in ("lower", "upper", "bf16_lower", "bf16_upper"):
        result["gate_" + name] = np.zeros((2, 2, 36, 128), dtype=np.uint32)
    for name in ("amax_lower", "amax_upper"):
        result["gate_" + name] = np.zeros((2, 2, 36), dtype=np.uint32)
    for name in ("header_lower", "header_upper"):
        result["gate_" + name] = np.zeros((2, 2, 36), dtype=np.int16)
    for name in ("code_lower", "code_upper"):
        result["gate_" + name] = np.zeros((2, 2, 36, 128), dtype=np.int16)
    for name in ("data", "raw_box", "exact_max", "header"):
        result["gate_" + name] = np.zeros((2, 2, 36), dtype=np.bool_)
    return result


def run(output):
    output.resolve().relative_to(ROOT / "results")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, status="running", provenance=source_provenance(ROOT, SOURCES),
                  python=platform.python_version(), numpy=np.__version__, branches=BRANCHES,
                  traces=TRACES, steps=36, geometry=dict(M=1, K=128, N=128, input_format="BF16"),
                  controller_contract=CONTRACT, recipes=[dict(id=r.identifier, name=r.name,
                      weight_word=word16(r.weight), bias_word=word16(r.bias)) for r in RECIPES],
                  receipt_format=dict(version=1, base_bytes=BASE_BYTES, known_bytes=KNOWN_BYTES,
                                      source_bytes=UNKNOWN_BYTES, encoded_budget=512,
                                      meaning="serialized recovery transcript, not Python heap or full memory"),
                  score=dict(common_gemm_instructions_per_trace=36,
                             variable_fields=["encoded_code_payload_bits", "observer_updates", "adaptive_setups"],
                             parametric_probe=dict(k=4, T=36, J=32,
                                 reference_difference="kappa+T*(o-w)", candidate_difference="kappa+T*o-k*w",
                                 comparison_bias="-J*w"),
                             modeled_hardware_energy=False, simulator_cost_is_separate=True),
                  claims=dict(model_execution=False, external_weights=False, closed_neural_model=False,
                              target_INT_MAC=False, hardware_timing=False, energy=False, novelty=False),
                  completed_steps=[], runs=[])
    save_report(output / "report.json", report)
    arrays = arrays_for_run()
    events = {}
    try:
        for bi, branch in enumerate(BRANCHES):
            events[branch] = {}
            for ti, trace in enumerate(TRACES):
                source = initial_input()
                state, mode = np.float32(1), 0
                controller = ShadowController("eager" if ti == 4 else "deferred") if ti >= 4 else None
                details = dict(events=[], bounds=[], queries=[])
                events[branch][trace] = details
                modeled = dict(gemm_instructions=0, encoded_code_payload_bits=0,
                               scale_header_entries=0, observer_updates=0,
                               adaptive_setups=int(ti not in (2, 3)))
                for step, recipe_id in enumerate(program(branch)):
                    recipe = RECIPES[recipe_id]
                    arrays["input"][bi, ti, step] = source.view(np.uint32)[0]
                    raw = ordered_reference(source, recipe) if ti in (0, 2) else four_chain_candidate(source, recipe)
                    arrays["raw"][bi, ti, step] = raw.view(np.uint32)[0]
                    if controller is not None:
                        error, metadata = weighted_allowance(source, recipe)
                        result = controller.process(recipe_id, source, raw, error)
                        details["events"].append(result["event"])
                        details["bounds"].append(metadata)
                        for name, value in result["enclosure"].items():
                            key = "gate_" + name
                            if key in arrays:
                                arrays[key][bi, ti - 4, step] = (
                                    value.view(np.uint32)[0] if value.dtype == np.float32 else value[0])
                        state, mode, bits = result["state"], result["mode"], result["bits"]
                        codes, header, reconstructed = result["codes"], result["header"], result["reconstruction"]
                        emitted = result["raw"]
                        low, high = result["interval"]
                    else:
                        if ti in (2, 3):
                            state, mode, bits = np.float32(0), 1, 8
                        else:
                            updated, next_mode = observer_update(maximum(raw), state=state, mode=mode)
                            state, mode = np.float32(updated), int(next_mode)
                            bits = 4 if mode == 0 else 8
                        emitted = raw
                        codes, header, reconstructed = encode(bf16(emitted), bits)
                        low = high = state
                    arrays["emitted_raw"][bi, ti, step] = emitted.view(np.uint32)[0]
                    arrays["converted"][bi, ti, step] = bf16(emitted).view(np.uint32)[0]
                    arrays["codes"][bi, ti, step] = codes[0]
                    arrays["header"][bi, ti, step] = header[0]
                    arrays["reconstructed"][bi, ti, step] = reconstructed.view(np.uint32)[0]
                    arrays["state"][bi, ti, step] = word16(state)
                    arrays["interval_low"][bi, ti, step] = word16(low)
                    arrays["interval_high"][bi, ti, step] = word16(high)
                    arrays["mode"][bi, ti, step], arrays["bits"][bi, ti, step] = mode, bits
                    modeled["gemm_instructions"] += 1
                    modeled["encoded_code_payload_bits"] += 128 * bits
                    modeled["scale_header_entries"] += 1
                    modeled["observer_updates"] += int(ti not in (2, 3))
                    source = reconstructed.copy()
                    report["completed_steps"].append([bi, ti, step])
                summary = dict(branch=branch, trace=trace, modeled_policy=modeled)
                if controller is not None:
                    details["queries"] = controller.queries
                    summary["simulator"] = dict(controller.counters,
                        candidate_producer_calls=36, weighted_bound_products=36 * 128,
                        weighted_bound_tree_additions=36 * 127,
                        coefficient_generation_calls=36 * 2,
                        bound_coefficient_products=36,
                        bound_bias_additions=sum(bool(RECIPES[i].bias) for i in program(branch)),
                        note="instrumented software work and encoded retention; not timing, energy or complete heap")
                report["runs"].append(summary)
                print(json.dumps(summary), flush=True)
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        np.savez_compressed(output / "traces.npz", **arrays)
        (output / "events.json").write_text(json.dumps(events, indent=2) + "\n")
        report["retained_files"] = {name: dict(bytes=(output / name).stat().st_size,
            sha256=sha256((output / name).read_bytes()).hexdigest()) for name in ("traces.npz", "events.json")}
        save_report(output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
