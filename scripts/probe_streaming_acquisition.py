"""Frozen native check of final cut state versus forward acquisition state.

Run only in the bounded hosted environment. Native tables use the previously
audited rational oracle, independently of the new reverse/packed decoders.
"""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import platform
import subprocess
from zipfile import ZipFile

from audit_continuation_summary import round_significand
from streaming_threshold import pack_forward, packed_cut, reverse_cut

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "reports/statistics/2026-12-13-continuation-summary/evidence.zip"
FIXTURE_HASH = "870bb62cb1b8c35e94327746319fd049a01c06d27c2713c4bda2040b1ad84187"
MEMBER_HASH = "d4c106afcceb1a5e6ee6fdf32bc40cca091187dcc4e94cdbf59a00d8206419a1"
ORACLE_HASH = "3c52c0a0ddc816653a80356c9cc9413b303aed8eb519c32806de6366566864a5"
EARLY_CASES = ((6, 1), (7, 2), (8, 3), (24, 7))
BLOCKS = ((1, 2, 2, 1, 1, 1), (2, 1, 2, 1, 1, 1))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def native(tape, initial, precision):
    value = Fraction(initial)
    for term in tape:
        value = round_significand(value + term, precision)
    require(value.denominator == 1, "native code left the integer lattice")
    return int(value)


def tape(bits):
    return [term for value in bits for term in BLOCKS[value]]


def last_true(values):
    require(all(a >= b for a, b in zip(values, values[1:])),
            "native predicate is not a context prefix")
    return max((i for i, value in enumerate(values) if value), default=-1)


def old_groups():
    require(sha256(FIXTURE.read_bytes()).hexdigest() == FIXTURE_HASH, "old capsule changed")
    oracle = ROOT / "scripts/audit_continuation_summary.py"
    require(sha256(oracle.read_bytes()).hexdigest() == ORACLE_HASH, "native oracle changed")
    with ZipFile(FIXTURE) as archive:
        data = archive.read("families.json")
    require(sha256(data).hexdigest() == MEMBER_HASH, "old family member changed")
    return json.loads(data)


def tail_table(precision, length):
    boundary = 1 << precision
    rows = []
    for coefficient in range(2 * length + 1):
        row = []
        for threshold in range(2 * length + 1):
            value = native((-boundary, -(4 * threshold - 2)),
                           boundary + 4 * coefficient, precision)
            require(value == 4 * (coefficient - threshold) + 2, "native tail identity failed")
            require(abs(value) >= 2, "native sign margin vanished")
            if precision == 24:
                require(round_significand(value, 8) == value, "final BF16 changed a tail value")
                require(round_significand(-(4 * threshold - 2), 8) == -(4 * threshold - 2),
                        "tail source term is not BF16")
            row.append(value)
        rows.append(row)
    return dict(precision=precision, blocks=length, outputs_by_c_then_r=rows)


def late_group(group, tails):
    precision, length = group["precision"], group["blocks"]
    boundary = 1 << precision
    signatures, records = set(), []
    for record in group["records"]:
        bits, outputs = record["bits"], record["outputs"]
        coefficients = [(value - boundary) // 4 for value in outputs]
        require(all(value == boundary + 4 * c for value, c in zip(outputs, coefficients)),
                "old native prefix is not on the proved output lattice")
        require(coefficients == [length - i + sum(bits[i:]) for i in range(length + 1)],
                "old output identity disagrees with source word")
        packed = pack_forward(iter(bits))
        cuts = []
        for threshold in range(2 * length + 1):
            cut = last_true([tails[c][threshold] >= 0 for c in coefficients])
            require(reverse_cut(length, reversed(bits), threshold) == cut, "reverse cut failed")
            require(packed_cut(*packed, threshold) == cut, "forward packed control failed")
            cuts.append(cut)
        signature = tuple(cuts)
        require(signature not in signatures, "late-tail native signatures collided")
        signatures.add(signature)
        records.append(dict(bits=bits, cuts_by_r=cuts))
    require(group["exhaustive"] == (precision != 24), "old coverage contract changed")
    if group["exhaustive"]:
        require(len(signatures) == 1 << length, "old complete word coverage is incomplete")
    else:
        require(precision == 24 and length == 21 and len(signatures) == 62,
                "fixed selected-word native coverage changed")
    return dict(precision=precision, blocks=length, exhaustive=group["exhaustive"],
                distinct_prefix_functions=len(signatures), records=records)


def early_case(precision, size, tails):
    length, threshold, boundary = 3 * size, 4 * size, 1 << precision
    prefixes = []
    states = set()
    for bits in product((0, 1), repeat=size):
        outputs = [native(tape(bits), boundary - 8 * i, precision)
                   for i in range(length + 1)]
        states.update(outputs)
        prefixes.append(dict(bits=list(bits), outputs_by_i=outputs))
    transitions = []
    lookup = {}
    for state in sorted(states):
        outputs = [native(tape([0] * (2 * size - v) + [1] * v), state, precision)
                   for v in range(2 * size + 1)]
        transitions.append(dict(initial=state, outputs_by_v=outputs))
        lookup[state] = outputs
    functions, final_cuts, signatures = [], set(), set()
    early_bf16_counterexample = None
    for record in prefixes:
        bits = record["bits"]
        cuts = []
        for v in range(2 * size + 1):
            whole = bits + [0] * (2 * size - v) + [1] * v
            native_outputs = [lookup[state][v] for state in record["outputs_by_i"]]
            expected = [boundary + 4 * (length - i + sum(whole[i:]))
                        for i in range(length + 1)]
            require(native_outputs == expected, "factorized full native output identity failed")
            coefficients = [(value - boundary) // 4 for value in native_outputs]
            values = [tails[c][threshold] for c in coefficients]
            cut = last_true([value >= 0 for value in values])
            require(reverse_cut(length, reversed(whole), threshold) == cut,
                    "early fixed reverse decoder failed")
            require(packed_cut(*pack_forward(whole), threshold) == cut,
                    "early fixed forward control failed")
            cuts.append(cut)
            final_cuts.add(cut)
            if precision == 24:
                for i, (large, value) in enumerate(zip(native_outputs, values)):
                    encoded = round_significand(large, 8)
                    require(encoded == boundary, "early BF16 coalescence premise failed")
                    altered = native((-boundary, -(4 * threshold - 2)), encoded, precision)
                    if (altered >= 0) != (value >= 0) and early_bf16_counterexample is None:
                        early_bf16_counterexample = dict(prefix=bits, v=v, i=i,
                                                        native=value, early_bf16=altered)
        require(tuple(cuts) not in signatures, "early fixed prefix functions collided")
        signatures.add(tuple(cuts))
        functions.append(dict(bits=bits, cuts_by_v=cuts))
    require(final_cuts == set(range(-1, size + 1)), "final cut class count is not exact")
    witnesses = []
    histogram_counterexample = None
    for left, right in combinations(range(len(prefixes)), 2):
        a, b = prefixes[left]["bits"], prefixes[right]["bits"]
        index = next(i for i in range(size) if sum(a[i:]) != sum(b[i:]))
        v = size + index - max(sum(a[index:]), sum(b[index:]))
        require(0 <= v <= 2 * size, "constructed future is illegal")
        left_answer = index <= functions[left]["cuts_by_v"][v]
        right_answer = index <= functions[right]["cuts_by_v"][v]
        require(left_answer != right_answer, "same future/context failed to separate prefixes")
        witnesses.append([left, right, index, v])
        if sum(a) == sum(b) and histogram_counterexample is None:
            histogram_counterexample = witnesses[-1]
    require(size == 1 or histogram_counterexample is not None, "histogram negative control missing")
    require(precision != 24 or early_bf16_counterexample is not None,
            "early encoding negative control missing")
    return dict(precision=precision, prefix_blocks=size, blocks=length, r=threshold,
                prefixes=prefixes, future_transitions=transitions, cut_functions=functions,
                pair_witnesses=witnesses, final_cuts=sorted(final_cuts),
                distinct_prefix_functions=len(signatures),
                histogram_counterexample=histogram_counterexample,
                early_bf16_counterexample=early_bf16_counterexample)


def run(output):
    output = output.resolve()
    output.relative_to(ROOT / "results")
    status = subprocess.check_output(["git", "-c", "index.threads=1", "-c",
                                      "core.preloadIndex=false", "status", "--porcelain"], cwd=ROOT)
    require(not status, "commit sources before collecting evidence")
    groups = old_groups()
    pairs = {(group["precision"], group["blocks"]) for group in groups}
    pairs.update((precision, 3 * size) for precision, size in EARLY_CASES)
    tables = [tail_table(*pair) for pair in sorted(pairs)]
    lookup = {(item["precision"], item["blocks"]): item["outputs_by_c_then_r"] for item in tables}
    early = [early_case(p, m, lookup[p, 3 * m]) for p, m in EARLY_CASES]
    late = [late_group(group, lookup[group["precision"], group["blocks"]]) for group in groups]
    files = ("scripts/streaming_threshold.py", "scripts/probe_streaming_acquisition.py",
             "scripts/audit_continuation_summary.py", "scripts/research_log_capsule.py",
             "tests/test_streaming_threshold.py", ".github/workflows/streaming-acquisition.yml")
    report = dict(schema=1, status="passed", python=platform.python_version(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                   text=True).strip(),
                  source_sha256={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in files},
                  prior_capsule_sha256=FIXTURE_HASH, prior_family_member_sha256=MEMBER_HASH,
                  prior_source="74ec97e5e3464872b0894de37785d79edf528703",
                  contract=dict(early_cases=[list(item) for item in EARLY_CASES],
                                incoming_state="late", target="one fixed sign predicate",
                                acquisition="forward once, no source access after preparation",
                                reverse_control="external reverse access separately paid",
                                native_case="BF16 terms, FP32 RNE accumulation, K128/N128 shared columns",
                                factorization="complete early prefix/future/tail tables; retained old late-word set"),
                  claims=dict(general_proof_executed=False, novelty=False, neural_prevalence=False,
                              physical_memory_measured=False, simulator_speedup=False, target_energy=False),
                  counts=dict(early_prefixes=sum(len(item["prefixes"]) for item in early),
                              early_pair_witnesses=sum(len(item["pair_witnesses"]) for item in early),
                              early_queries=sum((len(item["prefixes"]) * (2 * item["prefix_blocks"] + 1)
                                                 * (item["blocks"] + 1)) for item in early),
                              late_words=sum(len(item["records"]) for item in late),
                              late_queries=sum(len(item["records"]) * (2 * item["blocks"] + 1)
                                               * (item["blocks"] + 1) for item in late),
                              native_tail_pairs=sum((2 * item["blocks"] + 1) ** 2 for item in tables)))
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("early.json", early), ("late.json", late),
                        ("tails.json", tables), ("report.json", report)):
        (output / name).write_text(json.dumps(value, separators=(",", ":")) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
