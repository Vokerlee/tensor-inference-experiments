"""Independent integer audit of feedback, receipts, decisions and both ledgers.

No producer, shadow-controller or receipt implementation is imported. NumPy
decodes the container; numerical claims use integer dyadics. Identical literal
weight columns permit exact proof reuse, while every retained column is checked.
"""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

import semantic_join_oracle as oracle


ROOT = Path(__file__).resolve().parents[1]
BRANCHES = ("probe", "coalescence")
TRACES = ("H-adaptive", "C-unrepaired", "H-fixed8", "C-fixed8", "C-eager", "C-deferred")
HEADER = struct.Struct("<BHHHHBI")
CHECKPOINT = struct.Struct("<IHB")
CURRENT = struct.Struct("<IHHHB")
KNOWN = struct.Struct("<BIBBH")
UNKNOWN = struct.Struct("<BIBBB")
WEIGHTS = [oracle.rounded(n, e) for n, e in ((1, 0), (193, -15), (1, -7), (53, -12), (1, -8), (1, -7))]
BIASES = [0, 0, oracle.rounded(1, -7), 0, oracle.rounded(1, -2), 0]
REGISTRY = b"".join(struct.pack("<BHH", i, w >> 16, b >> 16)
                    for i, (w, b) in enumerate(zip(WEIGHTS, BIASES, strict=True)))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def schedule(branch):
    return [0, 1, 2, 2] + ([3, 4] + [5] * 30 if branch == "probe" else [5] * 32)


def initial():
    row = [0] * 128
    for k, n, e in ((0, 8, 0), (1, 1, -22), (4, -8, 0), (5, 2, 0), (6, 1, -7)):
        row[k] = oracle.rounded(n, e)
    return row


def packed_input(row):
    require(len(row) == 128 and all(word & 0xFFFF == 0 for word in row), "invalid BF16 input row")
    return struct.pack("<128H", *(word >> 16 for word in row))


@lru_cache(maxsize=256)
def native(row, recipe):
    h, c, _ = oracle.native_dot(list(row), [WEIGHTS[recipe]] * 128)
    if BIASES[recipe]:
        h, c = oracle.add(h, BIASES[recipe]), oracle.add(c, BIASES[recipe])
    return h, c


def gamma(depth):
    low, high = 0, 0x7F7FFFFF
    while low < high:
        mid = (low + high) // 2
        if oracle.units(mid) * (2**24 - depth) >= depth << 149:
            high = mid
        else:
            low = mid + 1
    return low


def allowance(row, recipe):
    total = oracle.upper_tree(oracle.upper_product(word & 0x7FFFFFFF, WEIGHTS[recipe]) for word in row)
    extra = int(bool(BIASES[recipe]))
    if extra:
        total = oracle.upper_add(total, BIASES[recipe])
    coefficient = oracle.upper_add(gamma(129 + extra), gamma(37 + extra))
    return oracle.upper_product(coefficient, total), dict(
        source_sum_word=total, coefficient_word=coefficient,
        reference_depth=129 + extra, candidate_depth=37 + extra,
        live_products=128, live_tree_additions=127, bias_allowance_additions=extra,
        constant_weight_summary=True, diagnostic_product_computed=False)


def read_wire(encoded):
    data = bytes.fromhex(encoded)
    require(len(data) >= 62, "incomplete wire state")
    version, k, n, lower, upper, policy, budget = HEADER.unpack_from(data)
    require((version, k, n, lower, upper) == (1, 128, 128, 0x3F00, 0x4000), "wire contract changed")
    require(policy in (0, 1) and 62 <= len(data) <= budget, "encoded budget exceeded")
    offset = HEADER.size
    require(data[offset:offset + 30] == REGISTRY, "weight/bias version changed")
    offset += 30
    checkpoint = CHECKPOINT.unpack_from(data, offset)
    offset += CHECKPOINT.size
    current = CURRENT.unpack_from(data, offset)
    offset += CURRENT.size
    history = data[offset:]
    records, offset = [], 0
    previous_step, previous_mode = checkpoint[0], checkpoint[2]
    for word in (checkpoint[1], current[1], current[2], current[3]):
        require(0 <= word < 0x7F80, "invalid native statistic word")
    require(current[2] <= current[1] <= current[3], "statistic outside shadow interval")
    while offset < len(history):
        kind = history[offset]
        require(kind in (0, 1), "invalid packet kind")
        size = 41 if kind == 0 else 296
        packet = history[offset:offset + size]
        require(len(packet) == size and sha256(packet[:-32]).digest() == packet[-32:], "changed packet")
        if kind == 0:
            _, step, previous, following, maximum = KNOWN.unpack_from(packet)
            require(0 <= maximum < 0x7F80, "invalid maximum receipt")
            record = dict(kind=0, step=step, previous=previous, following=following,
                          maximum=maximum, packet=packet)
        else:
            _, step, recipe, previous, following = UNKNOWN.unpack_from(packet)
            require(0 <= recipe < 6, "unknown recipe")
            source = packet[UNKNOWN.size:-32]
            require(all(word & 0x7F80 != 0x7F80 for word in struct.unpack("<128H", source)),
                    "nonfinite retained input")
            record = dict(kind=1, step=step, recipe=recipe, previous=previous,
                          following=following, input=source, packet=packet)
        require(step == previous_step + 1 and previous == previous_mode and following in (0, 1),
                "noncausal packet sequence")
        previous_step, previous_mode = step, following
        records.append(record)
        offset += size
    require(previous_step == current[0] and previous_mode == current[4], "current history mismatch")
    if not records:
        require(checkpoint == (current[0], current[1], current[4])
                and current[1] == current[2] == current[3], "missing exact checkpoint")
    return dict(policy=policy, budget=budget, checkpoint=checkpoint, current=current,
                history=history, records=records, size=len(data))


def check_gate(arrays, bi, ai, step, candidate, radius):
    fields = {name[5:]: values[bi, ai, step] for name, values in arrays.items() if name.startswith("gate_")}
    low, high = fields["lower"].tolist(), fields["upper"].tolist()
    below, above = [], []
    for column in range(128):
        require(oracle.units(low[column]) <= oracle.units(candidate) - oracle.units(radius)
                and oracle.units(high[column]) >= oracle.units(candidate) + oracle.units(radius),
                "unsound producer enclosure")
        below.append(oracle.bf16(low[column]))
        above.append(oracle.bf16(high[column]))
    require(fields["bf16_lower"].tolist() == below and fields["bf16_upper"].tolist() == above,
            "converted enclosure changed")
    a_low = max(0 if oracle.units(a) <= 0 <= oracle.units(b)
                else min(a & 0x7FFFFFFF, b & 0x7FFFFFFF) for a, b in zip(below, above, strict=True))
    a_high = max(max(a & 0x7FFFFFFF, b & 0x7FFFFFFF) for a, b in zip(below, above, strict=True))
    require((int(fields["amax_lower"]), int(fields["amax_upper"])) == (a_low, a_high), "max interval changed")
    header_low, header_high = oracle.header(oracle.units(a_low), 4), oracle.header(oracle.units(a_high), 4)
    require((int(fields["header_lower"]), int(fields["header_upper"])) == (header_low, header_high),
            "header interval changed")
    code_low = [oracle.code(value, header_high, 4) for value in below]
    code_high = [oracle.code(value, header_high, 4) for value in above]
    require(fields["code_lower"].tolist() == code_low and fields["code_upper"].tolist() == code_high,
            "code interval changed")
    data_ok = header_low == header_high and code_low == code_high
    require(bool(fields["data"]) == data_ok and bool(fields["exact_max"]) == (a_low == a_high)
            and bool(fields["raw_box"]) == (below == above)
            and bool(fields["header"]) == (header_low == header_high), "data gate changed")
    return a_low, a_high, data_ok


def replay_packets(before, bi, ti, arrays, trigger, queries):
    cursor, state16, mode = before["checkpoint"]
    state = state16 << 16
    required = []
    for record in before["records"]:
        source_step = record["step"]
        row = arrays["input"][bi, ti, source_step - 1].tolist()
        recipe = schedule(BRANCHES[bi])[source_step - 1]
        h = native(tuple(row), recipe)[0]
        maximum = oracle.bf16(h) & 0x7FFFFFFF
        if record["kind"]:
            require(record["input"] == packed_input(row) and record["recipe"] == recipe,
                    "receipt lost the actual old source version")
            required.append(source_step)
        else:
            require(record["maximum"] == maximum >> 16, "false exact maximum receipt")
        require(record["previous"] == mode and source_step == cursor + 1, "replay order changed")
        state, mode = oracle.observer(maximum, state=state, mode=mode)
        require(mode == record["following"], "replay contradicted committed decision")
        cursor = source_step
    require(cursor == trigger - 1, "recovery skipped old updates")
    return state, mode, required


def audit(directory):
    report = json.loads((directory / "report.json").read_text())
    require(report["status"] == "complete" and report["schema"] == 1, "incomplete stream")
    require(report["branches"] == list(BRANCHES) and report["traces"] == list(TRACES)
            and report["steps"] == 36, "frozen program changed")
    require(report["geometry"] == dict(M=1, K=128, N=128, input_format="BF16"), "geometry changed")
    require(report["controller_contract"] == dict(observer="bf16-after-conversion",
        scale_source="current-maximum", raw_fanout=False, producer_mode_dependent=False,
        score_source="certified-encoded-interface", rounding="deterministic-rne"), "hidden state dependency changed")
    require(report["recipes"] == [dict(id=i, name=name, weight_word=WEIGHTS[i] >> 16,
        bias_word=BIASES[i] >> 16) for i, name in enumerate(
            ("initial", "settle", "warm", "probe", "after-probe", "identity-value"))], "recipe contract changed")
    require(report["completed_steps"] == [[b, t, s] for b in range(2) for t in range(6) for s in range(36)],
            "omitted stream stages")
    require(report["receipt_format"]["base_bytes"] == 62
            and report["receipt_format"]["known_bytes"] == 41
            and report["receipt_format"]["source_bytes"] == 296
            and report["receipt_format"]["encoded_budget"] == 512, "wire accounting changed")
    require(report["score"] == dict(common_gemm_instructions_per_trace=36,
        variable_fields=["encoded_code_payload_bits", "observer_updates", "adaptive_setups"],
        parametric_probe=dict(k=4, T=36, J=32, reference_difference="kappa+T*(o-w)",
            candidate_difference="kappa+T*o-k*w", comparison_bias="-J*w"),
        modeled_hardware_energy=False, simulator_cost_is_separate=True), "score contract changed")
    require(report["claims"] == dict(model_execution=False, external_weights=False,
        closed_neural_model=False, target_INT_MAC=False, hardware_timing=False,
        energy=False, novelty=False), "unsupported claim added")
    expected_sources = {"shadow_stream_arithmetic.py", "shadow_controller_state.py",
        "probe_shadow_controller_stream.py", "audit_shadow_controller_stream.py",
        "native_join_arithmetic.py", "semantic_join_certificates.py", "semantic_join_oracle.py",
        "bf16_observation_contract.py", "experiment_evidence.py", "array_evidence_audit.py"}
    require(set(report["provenance"]["source_sha256"]) == expected_sources, "source binding omitted")
    for name, digest in report["provenance"]["source_sha256"].items():
        require(Path(name).name == name and sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest,
                "executed source changed")
    require(set(report["retained_files"]) == {"traces.npz", "events.json"}, "evidence binding omitted")
    for name, metadata in report["retained_files"].items():
        require(Path(name).name == name, "evidence path escapes result")
        data = (directory / name).read_bytes()
        require(len(data) == metadata["bytes"] and sha256(data).hexdigest() == metadata["sha256"], "evidence changed")
    with np.load(directory / "traces.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    schema = {}
    for name in ("input", "raw", "emitted_raw", "converted", "reconstructed"):
        schema[name] = ((2, 6, 36, 128), "<u4")
    schema["codes"] = ((2, 6, 36, 128), "<i2")
    for name in ("state", "interval_low", "interval_high"):
        schema[name] = ((2, 6, 36), "<u2")
    for name in ("mode", "bits"):
        schema[name] = ((2, 6, 36), "|u1")
    schema["header"] = ((2, 6, 36), "<i2")
    for name in ("lower", "upper", "bf16_lower", "bf16_upper"):
        schema["gate_" + name] = ((2, 2, 36, 128), "<u4")
    for name in ("amax_lower", "amax_upper"):
        schema["gate_" + name] = ((2, 2, 36), "<u4")
    for name in ("header_lower", "header_upper"):
        schema["gate_" + name] = ((2, 2, 36), "<i2")
    for name in ("code_lower", "code_upper"):
        schema["gate_" + name] = ((2, 2, 36, 128), "<i2")
    for name in ("data", "raw_box", "exact_max", "header"):
        schema["gate_" + name] = ((2, 2, 36), "|b1")
    require(set(arrays) == set(schema) and all(arrays[name].shape == shape and arrays[name].dtype.str == dtype
                                             for name, (shape, dtype) in schema.items()), "array schema changed")
    events = json.loads((directory / "events.json").read_text())
    require(set(events) == set(BRANCHES) and all(set(events[b]) == set(TRACES) for b in BRANCHES),
            "trajectory events changed")
    require(len(report["runs"]) == 12, "omitted run ledger")
    summaries = []
    for bi, branch in enumerate(BRANCHES):
        for ti, trace in enumerate(TRACES):
            previous = initial()
            state, mode = 0x3F800000, 0
            counters = dict(data_gate_calls=0, native_observer_calls=0, causal_replay_updates=0,
                            reference_calls=0, reference_products=0, reference_additions=0,
                            receipt_bytes_written=0, receipt_bytes_read=0, retired_receipt_bytes=0,
                            receipt_hash_input_bytes=0, encoded_retention_peak=62,
                            recovery_events=0, certified_checkpoint_events=0)
            detail = events[branch][trace]
            require(set(detail) == {"events", "bounds", "queries"}
                    and all(isinstance(q.get("trigger_step"), int) and 1 <= q["trigger_step"] <= 36
                            for q in detail["queries"])
                    and (ti >= 4 or not detail["queries"]), "unaccounted reference query")
            require(len(detail["events"]) == len(detail["bounds"]) == (36 if ti >= 4 else 0), "missing algorithm events")
            payload = 0
            for step0, recipe in enumerate(schedule(branch)):
                step = step0 + 1
                require(arrays["input"][bi, ti, step0].tolist() == previous,
                        "numerical source was teacher-forced or changed")
                h, c = native(tuple(previous), recipe)
                raw = h if ti in (0, 2) else c
                require(arrays["raw"][bi, ti, step0].tolist() == [raw] * 128, "native GEMM graph changed")
                emitted = raw
                if ti < 4:
                    if ti in (2, 3):
                        state, mode, bits = 0, 1, 8
                    else:
                        state, mode = oracle.observer(oracle.bf16(raw) & 0x7FFFFFFF, state=state, mode=mode)
                        bits = 4 if mode == 0 else 8
                    low = high = state
                else:
                    event = detail["events"][step0]
                    require((event["step"], event["recipe"]) == (step, recipe), "event index changed")
                    before, after = read_wire(event["before"]), read_wire(event["after"])
                    require(before["policy"] == after["policy"] == ti - 4, "wrong recovery policy")
                    require(before["current"][0] == step0 and before["current"][1] << 16 == state
                            and before["current"][4] == mode, "controller did not consume its prior state")
                    reference_prior = 0x3F800000 if not step0 else int(arrays["state"][bi, 0, step0 - 1]) << 16
                    reference_mode_prior = 0 if not step0 else int(arrays["mode"][bi, 0, step0 - 1])
                    require(before["current"][2] << 16 <= reference_prior <= before["current"][3] << 16
                            and mode == reference_mode_prior, "reference entry invariant failed")
                    radius, expected_bound = allowance(previous, recipe)
                    metadata = detail["bounds"][step0]
                    require(metadata == dict(expected_bound, radius_word=radius), "weighted bias/depth allowance changed")
                    require(abs(oracle.units(h) - oracle.units(c)) <= oracle.units(radius), "unsound native discrepancy bound")
                    a_low, a_high, data_ok = check_gate(arrays, bi, ti - 4, step0, c, radius)
                    low, ml = oracle.observer(a_low, state=before["current"][2] << 16, mode=mode)
                    high, mh = oracle.observer(a_high, state=before["current"][3] << 16, mode=mode)
                    candidate_state, candidate_mode = oracle.observer(oracle.bf16(c) & 0x7FFFFFFF, state=state, mode=mode)
                    mode_ok, state_ok = ml == mh == candidate_mode, low == high
                    expected_original = dict(low_word=low >> 16, high_word=high >> 16,
                        mode_low=ml, mode_high=mh, mode_certified=mode_ok,
                        complete_state_certified=state_ok, maximum_low=a_low >> 16, maximum_high=a_high >> 16)
                    require(event["original"] == expected_original, "native shadow transition changed")
                    # The frozen correct reference path always selects INT4.
                    reason = "mode" if not mode_ok else ("state" if ti == 4 and not state_ok else None)
                    if reason is None and not data_ok:
                        reason = "data"
                    packet_size = 41 if a_low == a_high else 296
                    if reason is None and not state_ok and before["size"] + packet_size > 512:
                        reason = "budget"
                    require(event["recovery"] == reason, "incorrect recovery trigger")
                    counters["data_gate_calls"] += 1
                    counters["native_observer_calls"] += 3
                    queries = [q for q in detail["queries"] if q["trigger_step"] == step]
                    if reason is not None:
                        restored, restored_mode, required = replay_packets(before, bi, ti, arrays, step, queries)
                        require((restored, restored_mode) == (reference_prior, reference_mode_prior), "incorrect causal recovery")
                        if a_low != a_high or not data_ok:
                            required.append(step)
                        require([q["source_step"] for q in queries] == required, "missing, extra or duplicate reference query")
                        for query in queries:
                            i = query["source_step"] - 1
                            old_recipe = schedule(branch)[i]
                            old_source = arrays["input"][bi, ti, i].tolist()
                            true_max = oracle.bf16(native(tuple(old_source), old_recipe)[0]) & 0x7FFFFFFF
                            require(query["recipe"] == old_recipe and query["input_hex"] == packed_input(old_source).hex()
                                    and query["maximum_word"] == true_max >> 16, "callback used a changed source or false maximum")
                            require(query["products"] == 16384 and query["additions"] == 128 * (129 + int(bool(BIASES[old_recipe]))), "callback cost changed")
                            require(query["reason"] == reason, "callback reason changed")
                            counters["reference_calls"] += 1
                            counters["reference_products"] += query["products"]
                            counters["reference_additions"] += query["additions"]
                        state, mode = oracle.observer(oracle.bf16(h) & 0x7FFFFFFF, state=restored, mode=restored_mode)
                        low = high = state
                        counters["recovery_events"] += 1
                        counters["causal_replay_updates"] += len(before["records"])
                        counters["native_observer_calls"] += len(before["records"]) + 1
                        counters["receipt_bytes_read"] += len(before["history"])
                        counters["receipt_hash_input_bytes"] += sum(len(r["packet"]) - 32 for r in before["records"])
                        require(not after["history"], "recovered segment was not retired")
                        if not data_ok:
                            emitted = h
                    else:
                        require(not queries, "reference result acquired without a recorded reason")
                        state, mode = candidate_state, candidate_mode
                        if state_ok:
                            counters["certified_checkpoint_events"] += 1
                            require(not after["history"], "exact state did not release obsolete history")
                        else:
                            if a_low == a_high:
                                body = KNOWN.pack(0, step, before["current"][4], mode, a_low >> 16)
                            else:
                                body = UNKNOWN.pack(1, step, recipe, before["current"][4], mode) + packed_input(previous)
                            packet = body + sha256(body).digest()
                            require(after["history"] == before["history"] + packet
                                    and after["checkpoint"] == before["checkpoint"], "missing owned recovery receipt")
                            counters["receipt_bytes_written"] += len(packet)
                            counters["receipt_hash_input_bytes"] += len(body)
                    if reason is not None or state_ok:
                        counters["retired_receipt_bytes"] += len(before["history"])
                        require(after["checkpoint"] == (step, state >> 16, mode), "checkpoint has wrong reference state")
                    counters["encoded_retention_peak"] = max(counters["encoded_retention_peak"], after["size"])
                    require(after["current"] == (step, state >> 16, low >> 16, high >> 16, mode), "saved current state changed")
                    require(event["counters"] == counters and event["reference_data_used"] == (not data_ok), "software ledger changed")
                    bits = 4 if mode == 0 else 8
                    reference_state = int(arrays["state"][bi, 0, step0]) << 16
                    require(low <= reference_state <= high and mode == int(arrays["mode"][bi, 0, step0]), "reference exit invariant failed")
                converted = oracle.bf16(emitted)
                codes, exponent, decoded = oracle.encode([converted] * 128, bits)
                require(arrays["emitted_raw"][bi, ti, step0].tolist() == [emitted] * 128
                        and arrays["converted"][bi, ti, step0].tolist() == [converted] * 128,
                        "emitted finite representation changed")
                require(arrays["codes"][bi, ti, step0].tolist() == codes
                        and int(arrays["header"][bi, ti, step0]) == exponent
                        and arrays["reconstructed"][bi, ti, step0].tolist() == decoded, "encoding changed")
                require((int(arrays["state"][bi, ti, step0]), int(arrays["mode"][bi, ti, step0]), int(arrays["bits"][bi, ti, step0]))
                        == (state >> 16, mode, bits), "native controller output changed")
                require((int(arrays["interval_low"][bi, ti, step0]), int(arrays["interval_high"][bi, ti, step0]))
                        == (low >> 16, high >> 16), "interval output changed")
                if ti >= 4:
                    require(codes == arrays["codes"][bi, 0, step0].tolist()
                            and exponent == int(arrays["header"][bi, 0, step0]), "corrected data differs from H")
                previous = decoded
                payload += 128 * bits
            modeled = dict(gemm_instructions=36, encoded_code_payload_bits=payload,
                           scale_header_entries=36, observer_updates=0 if ti in (2, 3) else 36,
                           adaptive_setups=int(ti not in (2, 3)))
            row = report["runs"][bi * 6 + ti]
            require(row["branch"] == branch and row["trace"] == trace and row["modeled_policy"] == modeled,
                    "modeled resource ledger changed")
            if ti >= 4:
                expected_sim = dict(counters, candidate_producer_calls=36, weighted_bound_products=4608,
                    weighted_bound_tree_additions=4572, coefficient_generation_calls=72,
                    bound_coefficient_products=36, bound_bias_additions=sum(bool(BIASES[i]) for i in schedule(branch)))
                require(set(row["simulator"]) == set(expected_sim) | {"note"}
                        and all(row["simulator"][k] == v for k, v in expected_sim.items()), "simulation ledger changed")
            summaries.append(dict(branch=branch, trace=trace, payload_bits=payload,
                                  queries=counters["reference_calls"] if ti >= 4 else None))
    result = dict(status="passed", stages=432, scalar_outputs_checked=55296,
                  branches=2, trajectories_per_branch=6, summaries=summaries,
                  native_proof_cache_entries=native.cache_info().currsize,
                  equal_literal_columns=True, sampled_columns=False,
                  producer_or_controller_imported=False, hardware_energy_claim=False)
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
