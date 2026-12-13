"""Independent integer proof checks for directed post-divergence enclosures.

No producer, source-bound routine or active-controller implementation is
imported. Conservative source fields need not be minimal; all are checked
against exact source quantities, then every native transfer is rederived.
"""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import semantic_join_oracle as o


ROOT = Path(__file__).resolve().parents[1]
PROGRAM = (0, 1, 2, 2, 3, 4, 5)
FIRST = tuple(o.rounded(a, b) for a, b in ((1, 0), (193, -15), (1, -7), (53, -12), (1, -7), (1, -12)))
OTHER = (*FIRST[:3], o.rounded(3, -8), *FIRST[4:])
BIAS = (0, 0, o.rounded(1, -7), 0, 0, o.rounded(3, -1))
BOUND_KEYS = ("negative", "positive", "error", "source_sum", "reference_sum", "gamma_h", "gamma_c",
    "underflow_h", "underflow_c", "round_h", "round_c", "round_total", "admission_h", "admission_c",
    "symmetric_radius")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def initial():
    result = [0] * 128
    for k, n, e in ((0, 8, 0), (1, 1, -22), (4, -8, 0), (5, 2, 0), (6, 1, -7)):
        result[k] = o.rounded(n, e)
    return result


@lru_cache(maxsize=256)
def native(source, weight, bias):
    products = [o.product(x, weight) for x in source]
    h, lanes = 0, [0] * 4
    for k, product in enumerate(products):
        h = o.add(h, product)
        lanes[k % 4] = o.add(lanes[k % 4], product)
        o.units(h)
        o.units(lanes[k % 4])
    c = 0
    for lane in lanes:
        c = o.add(c, lane)
    h, c = o.add(0, h), o.add(0, c)
    if bias:
        h, c = o.add(h, bias), o.add(c, bias)
    o.units(h)
    o.units(c)
    return h, c


def gamma(depth):
    low, high = 0, 0x7F7FFFFF
    while low < high:
        mid = (low + high) // 2
        if o.units(mid) * (2**24 - depth) >= depth << 149:
            high = mid
        else:
            low = mid + 1
    return low


def check_bounds(source, low, high, recipe, fields):
    for value in fields.values():
        require(o.units(value) >= 0, "negative or nonfinite source bound")
    beta = max(o.units(FIRST[recipe]), o.units(OTHER[recipe]))
    dm = [o.units(x) - o.units(l) for x, l in zip(source, low, strict=True)]
    dp = [o.units(u) - o.units(x) for x, u in zip(source, high, strict=True)]
    require(min(dm + dp) >= 0, "candidate outside input hull")
    # Products below use integer units of 2^-298 rather than float arithmetic.
    source_sum = sum(abs(o.units(x)) * beta for x in source) + (o.units(BIAS[recipe]) << 149)
    exact = dict(negative=sum(dm) * beta, positive=sum(dp) * beta,
                 error=sum(max(a, b) for a, b in zip(dm, dp, strict=True)) * beta,
                 source_sum=source_sum)
    for name, value in exact.items():
        require(o.units(fields[name]) << 149 >= value, "unsound paid source summary: " + name)
    sh = o.upper_add(fields["source_sum"], fields["error"])
    require(fields["reference_sum"] == sh, "reference magnitude omitted input transport")
    gh, gc = gamma(130 + int(bool(BIAS[recipe]))), gamma(38 + int(bool(BIAS[recipe])))
    require((fields["gamma_h"], fields["gamma_c"]) == (gh, gc), "native product/bias depth changed")
    one = 0x3F800000
    kh, kc = (o.upper_product(128, o.upper_add(one, g)) for g in (gh, gc))
    rh = o.upper_add(o.upper_product(gh, sh), kh)
    rc = o.upper_add(o.upper_product(gc, fields["source_sum"]), kc)
    ah = o.upper_add(o.upper_product(o.upper_add(one, gh), sh), kh)
    ac = o.upper_add(o.upper_product(o.upper_add(one, gc), fields["source_sum"]), kc)
    expected = dict(underflow_h=kh, underflow_c=kc, round_h=rh, round_c=rc,
                    round_total=o.upper_add(rh, rc), admission_h=ah, admission_c=ac)
    expected["symmetric_radius"] = o.upper_add(fields["error"], expected["round_total"])
    require(all(fields[k] == v for k, v in expected.items()), "native rounding/admission arithmetic changed")
    require(max(o.units(ah), o.units(ac)) <= o.units(0x7F000000), "unexecuted path overflow not excluded")


def encodings(lower, upper):
    result = []
    for bits in (4, 8):
        cl, hl, rl = o.encode(lower, bits)
        cu, hu, ru = o.encode(upper, bits)
        require(hl == hu, "uncertified scale-header interval")
        result.append((cl, cu, hl, rl, ru))
    return result


def audit(directory):
    report = json.loads((directory / "report.json").read_text())
    require(report["schema"] == 1 and report["status"] == "complete", "incomplete programme")
    require(report["program"] == list(PROGRAM) and report["traces"] == ["A-H", "A-C", "B-H", "B-C"], "programme changed")
    require(report["geometry"] == dict(M=1, K=128, N=128, matrix_operands="BF16", mode="output-storage-only"), "geometry changed")
    require(report["contract"] == dict(rounding="unfused-rne-gradual", raw_fanout=False,
        mode_dependent_weights=False, observer="bf16-after-conversion", scale="current-maximum"), "unmodeled dependency")
    require(report["recipes"] == [dict(id=i, name=n, first=FIRST[i] >> 16, other=OTHER[i] >> 16,
        bias=BIAS[i] >> 16) for i, n in enumerate(("initial", "settle", "warm", "probe", "average", "shrink"))], "weight/bias version changed")
    require(report["completed_active"] == list(range(7)) and report["completed_truth"] == [[t, s] for t in range(4) for s in range(7)], "omitted stages")
    require(report["score"] == dict(common_gemm_instructions=7, observer_updates_adaptive=7,
        observer_updates_fixed=0, header_entries=7,
        reference_difference_interval=["kappa+7*o-5*w", "kappa+7*o-4*w"],
        symbolic_prices=True, hardware_energy=False), "comparison-cost contract changed")
    require(report["claims"] == dict(neural_model=False, novelty=False, practical_speedup=False, target_energy=False), "unsupported claim")
    require(report["software"] == dict(active_candidate_calls=7, active_reference_calls=0,
        prepared_weight_entries=98304, prepared_descriptor_payload_bytes=9240,
        live_summary_products=5376, note="partial instrumented work, not runtime or hardware energy"), "software cost changed")
    names = {"relational_rejoin_arithmetic.py", "probe_relational_rejoin.py", "audit_relational_rejoin.py",
        "native_join_arithmetic.py", "semantic_join_certificates.py", "bf16_observation_contract.py",
        "semantic_join_oracle.py", "experiment_evidence.py", "array_evidence_audit.py"}
    require(set(report["provenance"]["source_sha256"]) == names, "source binding omitted")
    for name, digest in report["provenance"]["source_sha256"].items():
        require(sha256((ROOT / "scripts" / name).read_bytes()).hexdigest() == digest, "source changed")
    metadata = report["arrays"]
    require(metadata["name"] == "traces.npz", "array path changed")
    payload = (directory / "traces.npz").read_bytes()
    require(len(payload) == metadata["bytes"] and sha256(payload).hexdigest() == metadata["sha256"], "arrays changed")
    with np.load(directory / "traces.npz", allow_pickle=False) as archive:
        a = {key: archive[key] for key in archive.files}
    schema = {name: ((4, 7, 128), "<u4") for name in ("input", "raw", "converted", "reconstructed")}
    schema.update(codes=((4, 7, 128), "<i2"), state=((4, 7), "<u2"),
                  mode=((4, 7), "|u1"), bits=((4, 7), "|u1"), header=((4, 7), "<i2"))
    for name in ("candidate_input", "candidate_raw", "candidate_reconstructed", "input_low", "input_high",
                 "lower", "upper", "symmetric_low", "symmetric_high", "bf16_low", "bf16_high", "output_low", "output_high"):
        schema["active_" + name] = ((7, 128), "<u4")
    for name in BOUND_KEYS:
        schema["bound_" + name] = ((7,), "<u4")
    for name, dtype in (("state_low", "<u2"), ("state_high", "<u2"), ("mode_mask", "|u1"),
                        ("low_min", "|u1"), ("low_max", "|u1"), ("data_join", "|b1"), ("symmetric_join", "|b1")):
        schema["active_" + name] = ((7,), dtype)
    for name in ("code_low", "code_high"):
        schema["active_" + name] = ((7, 2, 128), "<i2")
    schema["active_encoding_header"] = ((7, 2), "<i2")
    require(set(a) == set(schema) and all(a[k].shape == sh and a[k].dtype.str == dt for k, (sh, dt) in schema.items()), "schema changed")
    for ti in range(4):
        source, state, mode, cost = initial(), 0x3F800000, 0, 0
        for step, recipe in enumerate(PROGRAM):
            require(a["input"][ti, step].tolist() == source, "teacher-forced input")
            row = [native(tuple(source), FIRST[recipe] if j == 0 else OTHER[recipe], BIAS[recipe])[ti % 2] for j in range(128)]
            converted = [o.bf16(x) for x in row]
            if ti < 2:
                state, mode = o.observer(max(x & 0x7FFFFFFF for x in converted), state=state, mode=mode)
                bits = 4 if mode == 0 else 8
            else:
                state, mode, bits = 0, 1, 8
            codes, header, decoded = o.encode(converted, bits)
            require(a["raw"][ti, step].tolist() == row and a["converted"][ti, step].tolist() == converted, "native graph changed")
            require(a["codes"][ti, step].tolist() == codes and int(a["header"][ti, step]) == header
                    and a["reconstructed"][ti, step].tolist() == decoded, "encoding changed")
            require((int(a["state"][ti, step]), int(a["mode"][ti, step]), int(a["bits"][ti, step])) == (state >> 16, mode, bits), "controller changed")
            source, cost = decoded, cost + 128 * bits
        require(report["runs"][ti] == dict(trace=report["traces"][ti], gemm_instructions=7,
            code_payload_bits=cost, low_modes=int((a["bits"][ti] == 4).sum())), "policy ledger changed")
    low, high = initial(), initial()
    sl = su = 0x3F800000
    modes, low_min, low_max = {0}, 0, 0
    for step, recipe in enumerate(PROGRAM):
        source = a["candidate_input"][step].tolist() if "candidate_input" in a else a["active_candidate_input"][step].tolist()
        raw = a["active_candidate_raw"][step].tolist()
        require(source == a["input"][1, step].tolist() and raw == a["raw"][1, step].tolist()
            and a["active_candidate_reconstructed"][step].tolist() == a["reconstructed"][1, step].tolist(), "active candidate has a different trajectory")
        require(a["active_input_low"][step].tolist() == low and a["active_input_high"][step].tolist() == high, "stale source box")
        href = a["input"][0, step].tolist()
        require(all(o.units(l) <= o.units(x) <= o.units(u) for l, x, u in zip(low, href, high, strict=True)), "reference outside entry box")
        fields = {k: int(a["bound_" + k][step]) for k in BOUND_KEYS}
        check_bounds(source, low, high, recipe, fields)
        lower, upper = a["active_lower"][step].tolist(), a["active_upper"][step].tolist()
        sym_low, sym_high = a["active_symmetric_low"][step].tolist(), a["active_symmetric_high"][step].tolist()
        for j in range(128):
            c, lo, hi = o.units(raw[j]), o.units(lower[j]), o.units(upper[j])
            require(lo <= c - o.units(fields["negative"]) - o.units(fields["round_total"])
                and hi >= c + o.units(fields["positive"]) + o.units(fields["round_total"]), "inward directed endpoint")
            require(o.units(sym_low[j]) <= c - o.units(fields["symmetric_radius"])
                and o.units(sym_high[j]) >= c + o.units(fields["symmetric_radius"]), "inward symmetric endpoint")
            require(lo <= o.units(int(a["raw"][0, step, j])) <= hi, "reference outside native output box")
        bl, bu = [o.bf16(x) for x in lower], [o.bf16(x) for x in upper]
        require(a["active_bf16_low"][step].tolist() == bl and a["active_bf16_high"][step].tolist() == bu, "BF16 enclosure changed")
        al = max(0 if o.units(l) <= 0 <= o.units(u) else min(l & 0x7FFFFFFF, u & 0x7FFFFFFF) for l, u in zip(bl, bu, strict=True))
        au = max(max(l & 0x7FFFFFFF, u & 0x7FFFFFFF) for l, u in zip(bl, bu, strict=True))
        endpoints = [(o.observer(al, state=sl, mode=q), o.observer(au, state=su, mode=q)) for q in modes]
        modes = set(q for (_, ql), (_, qu) in endpoints for q in range(ql, qu + 1))
        sl, su = min(t[0][0] for t in endpoints), max(t[1][0] for t in endpoints)
        low_min += int(modes == {0})
        low_max += int(0 in modes)
        require((int(a["active_state_low"][step]), int(a["active_state_high"][step]), int(a["active_mode_mask"][step]),
                 int(a["active_low_min"][step]), int(a["active_low_max"][step])) == (sl >> 16, su >> 16, sum(1 << q for q in modes), low_min, low_max), "state or accumulated cost range changed")
        require(sl <= int(a["state"][0, step]) << 16 <= su and int(a["mode"][0, step]) in modes, "reference controller outside enclosure")
        ee = encodings(bl, bu)
        for q, (cl, cu, header, _, _) in enumerate(ee):
            require(a["active_code_low"][step, q].tolist() == cl and a["active_code_high"][step, q].tolist() == cu
                and int(a["active_encoding_header"][step, q]) == header, "code/scale endpoints changed")
        low = [min(ee[q][3][j] for q in modes) for j in range(128)]
        high = [max(ee[q][4][j] for q in modes) for j in range(128)]
        require(a["active_output_low"][step].tolist() == low and a["active_output_high"][step].tolist() == high, "wrong encoded hull")
        se = encodings([o.bf16(x) for x in sym_low], [o.bf16(x) for x in sym_high])
        sym_join = all(min(se[q][3][j] for q in modes) == max(se[q][4][j] for q in modes) for j in range(128))
        require(bool(a["active_data_join"][step]) == (low == high) and bool(a["active_symmetric_join"][step]) == sym_join, "join flag changed")
    require(a["active_data_join"].tolist() == [True, True, True, True, False, False, True]
        and not bool(a["active_symmetric_join"][-1]), "frozen distinguishing prediction failed")
    require((low_min, low_max) == (4, 5), "comparison uncertainty was erased at the data join")
    result = dict(status="passed", truth_stages=28, active_stages=7, scalar_truth_outputs=3584,
        final_directed_join=True, final_symmetric_join=False, reference_low_modes_interval=[4, 5],
        payload_bits=[r["code_payload_bits"] for r in report["runs"]],
        native_pair_cache_entries=native.cache_info().currsize, producer_imported=False,
        source_field_minimality_claim=False, all_columns_checked=True, hardware_energy_claim=False)
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
