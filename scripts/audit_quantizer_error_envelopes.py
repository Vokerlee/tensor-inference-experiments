"""Independent finite-grid rectangle audit; imports no quantizer implementation."""

import argparse
from copy import deepcopy
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "scripts/guarded_dyadic_profiles.py", "scripts/dyadic_error_profiles.py",
    "scripts/probe_quantizer_error_envelopes.py", "scripts/audit_quantizer_error_envelopes.py",
    "scripts/research_log_capsule.py", "tests/test_quantizer_error_envelopes.py",
    ".github/workflows/quantizer-error-envelope.yml",
)
FIXTURES = (
    ("zeros", [0, 0]), ("one", [0x3F80]), ("fraction", [0x3FF0]),
    ("high-half", [0x42FF]), ("basic", [0x40E0, 0x40D0]),
    ("parent", [0x40D0, 0x40E1]),
    ("collision-safe", [0x40E1, 0x40E0, 0x40C0, 0x4080, 0]),
    ("collision-unsafe", [0x40E1, 0x40E0, 0x40C0, 0x4080, 0x40D0]),
    ("signed", [0xC0E0, 0x40D0, 0]), ("mixed", [0x4280, 0x3F00, 0x3F90]),
    ("tiny", [0x0080, 0x0081]), ("different-scales", [0x4280, 0x3F80, 0x3E00, 0x3F90]),
)
RADII = (F(0), F(1, 64), F(1, 16), F(1, 4), F(5, 8), F(8))


def need(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    return value


def fraction(pair):
    need(len(pair) == 2 and all(type(x) is int for x in pair) and pair[1] > 0,
         "invalid exact fraction")
    result = F(*pair)
    need([result.numerator, result.denominator] == pair, "noncanonical fraction")
    return result


@lru_cache(maxsize=1024)
def power(exponent):
    return F(2) ** exponent


@lru_cache(maxsize=1024)
def value(word):
    need(type(word) is int and 0 <= word < 65536, "invalid source bit word")
    magnitude = word & 32767
    raw_exponent, mantissa = divmod(magnitude, 128)
    need(raw_exponent < 255, "nonfinite source")
    number = mantissa * power(-133) if not raw_exponent else (128 + mantissa) * power(raw_exponent - 134)
    return -number if word & 32768 else number


def ceiling(number):
    need(number > 0, "nonpositive covering-scale argument")
    exponent = number.numerator.bit_length() - number.denominator.bit_length()
    while power(exponent) < number:
        exponent += 1
    while power(exponent - 1) >= number:
        exponent -= 1
    return exponent


def grid_error(number, exponent):
    step = power(exponent)
    index = number // step
    return min(number - index * step, (index + 1) * step - number)


def actual_error(values, q):
    maximum = max(map(abs, values), default=F(0))
    if not maximum:
        return F(0)
    exponent = ceiling(maximum / q)
    return max(grid_error(x, exponent) for x in values)


def check_profile(words, q, data):
    base = data["base"]
    maximum = max((w & 32767 for w in words), default=0)
    magnitude = value(maximum)
    lower = ceiling(magnitude / q) if maximum else None
    upper = ceiling(2 * magnitude) if maximum else None
    need((base["code_bound"], base["maximum"], base["lower"], base["upper"])
         == (q, maximum, lower, upper), "profile header mismatch")
    expected = [max(grid_error(value(w), a) for w in words) for a in range(lower, upper)] if maximum else []
    need([value(w) for w in base["errors"]] == expected, "profile residual mismatch")
    guard = max(grid_error(value(w), lower - 1) for w in words) if maximum else None
    need((value(data["guard"]) if data["guard"] is not None else None) == guard,
         "guard mismatch")
    gaps = []
    for word in words:
        magnitude_word = word & 32767
        need(not magnitude_word or magnitude_word >= 128, "subnormal source outside domain")
        if not magnitude_word:
            gaps.append(power(-126))
            continue
        neighbors = [magnitude_word - 1, magnitude_word + 1]
        distances = [abs(value(n) - value(magnitude_word)) for n in neighbors
                     if 128 <= n < 0x7F80]
        gaps.append(min(distances))
    need((power(data["gap_exponent"]) if data["gap_exponent"] is not None else None)
         == (min(gaps) if gaps else None), "minimum finite-source gap mismatch")
    return lower, upper


@lru_cache(maxsize=4096)
def interval_extrema(low, high, low_open, high_open, exponent, q):
    """Enumerate finite centers, half-way points and the two interval endpoints."""
    need(low < high or (low == high and not low_open and not high_open), "empty interval")
    step = power(exponent)
    centers = [(k, k * step) for k in range(-q, q + 1)]
    candidates = []
    for name, point, opened in (("low", low, low_open), ("high", high, high_open)):
        distance, nearest = min((abs(point - center), k) for k, center in centers)
        candidates.append(dict(error=distance, point=point, kind=name, index=nearest, attained=not opened))
    for k, center in centers:
        if low <= center <= high:
            attained = not ((center == low and low_open) or (center == high and high_open))
            candidates.append(dict(error=F(0), point=center, kind="center", index=k, attained=attained))
        if k < q:
            middle = center + step / 2
            if low <= middle <= high:
                attained = not ((middle == low and low_open) or (middle == high and high_open))
                candidates.append(dict(error=step / 2, point=middle, kind="midpoint", index=k,
                                       attained=attained))
    infimum = min(c["error"] for c in candidates)
    supremum = max(c["error"] for c in candidates)
    low_witness = next(c for c in candidates if c["error"] == infimum)
    high_witness = next(c for c in candidates if c["error"] == supremum)
    return dict(infimum=infimum, supremum=supremum, low_witness=low_witness, high_witness=high_witness,
                infimum_attained=any(c["attained"] and c["error"] == infimum for c in candidates),
                supremum_attained=any(c["attained"] and c["error"] == supremum for c in candidates))


def anchor_interval(interval, sign, threshold):
    low, high = interval
    if sign == 1:
        low, low_open, high_open = max(low, threshold), low <= threshold, False
    else:
        high, low_open, high_open = min(high, -threshold), False, high >= -threshold
    if low > high or (low == high and (low_open or high_open)):
        return None
    return low, high, low_open, high_open


def check_anchor_binding(branch, base, exponent, q):
    need(type(branch["anchor"]) is int and 0 <= branch["anchor"] < len(base), "wrong strict-anchor binding")
    need(branch["sign"] in (-1, 1), "wrong strict-anchor sign")
    interval = anchor_interval(base[branch["anchor"]], branch["sign"], q * power(exponent - 1))
    need(branch["interval"] == interval, "wrong strict-anchor interval/openness")


@lru_cache(maxsize=512)
def rectangle_oracle(words, radius, q):
    values = tuple(value(w) for w in words)
    maximum = max(map(abs, values))
    if maximum + radius == 0:
        return dict(words=words, radius=radius, q=q, infimum=F(0), supremum=F(0),
                    supremum_attained=True, scales=[], zero_witness=True, tail=None)
    upper = ceiling((maximum + radius) / q)
    lower = ceiling((maximum - radius) / q) if maximum > radius else upper - 10
    scales, lower_values, upper_values, upper_attained = [], [], [], []
    for exponent in range(lower, upper + 1):
        endpoint = q * power(exponent)
        base = [(max(x - radius, -endpoint), min(x + radius, endpoint)) for x in values]
        need(all(low <= high for low, high in base), "invalid clipped rectangle")
        extrema = [interval_extrema(low, high, False, False, exponent, q) for low, high in base]
        branches = []
        for i in range(len(values)):
            for sign in (-1, 1):
                interval = anchor_interval(base[i], sign, endpoint / 2)
                branch = dict(anchor=i, sign=sign, interval=interval)
                check_anchor_binding(branch, base, exponent, q)
                if interval is not None:
                    changed = interval_extrema(*interval, exponent, q)
                    component = [changed if j == i else item for j, item in enumerate(extrema)]
                    infimum = max(item["infimum"] for item in component)
                    supremum = max(item["supremum"] for item in component)
                    attained = any(item["supremum"] == supremum and item["supremum_attained"]
                                   for item in component)
                    branch.update(changed=changed, infimum=infimum, supremum=supremum,
                                  supremum_attained=attained)
                    lower_values.append(infimum)
                    upper_values.append(supremum)
                    upper_attained.append(attained)
                branches.append(branch)
        scales.append(dict(exponent=exponent, base=base, extrema=extrema, branches=branches))
    need(upper_values, "no nonempty covering-scale branch")
    supremum = max(upper_values)
    zero = maximum <= radius
    tail = None
    if zero:
        bound = power(lower - 2)
        need(bound <= supremum, "unvisited finer-scale tail is not dominated")
        tail = dict(last_omitted_exponent=lower - 1, halfstep_bound=bound, dominated=True)
    return dict(words=words, radius=radius, q=q, infimum=F(0) if zero else min(lower_values),
                supremum=supremum, supremum_attained=any(a and v == supremum for a, v
                                                       in zip(upper_attained, upper_values, strict=True)),
                scales=scales, zero_witness=zero, tail=tail)


def check_prediction(words, radius, q, data, oracle):
    result = data["envelope"]
    need(fraction(result["best"]) == oracle["infimum"], "false best extremum")
    proposed = fraction(result["upper"])
    need(result["upper_exact"] == bool(q % 2), "even/odd scope mismatch")
    need(proposed == oracle["supremum"] if q % 2 else proposed >= oracle["supremum"],
         "false worst extremum")
    witness = tuple(fraction(x) for x in data["witness"])
    need(len(witness) == len(words) and all(abs(value(w) - x) <= radius
         for w, x in zip(words, witness, strict=True)), "minimum witness outside source box")
    need(actual_error(witness, q) == oracle["infimum"] == fraction(data["witness_error"]),
         "constructed minimum witness failed actual scale")
    maximum = max(abs(value(w)) for w in words)
    lower = ceiling((maximum - radius) / q) if maximum > radius else None
    upper = ceiling((maximum + radius) / q) if maximum + radius else None
    need((result["lower_exponent"], result["upper_exponent"]) == (lower, upper), "wrong scale limits")
    base_lower = ceiling(maximum / q) if maximum else None
    reason = "contains-zero" if maximum <= radius else (
        "half-step-forces-zero" if maximum <= 2 * radius else "stored-response")
    queries = int(bool(maximum + radius)) + int(reason == "stored-response")
    need(result["lower_reason"] == reason and result["response_queries"] == queries
         and result["guard_used"] == (reason == "stored-response" and lower == base_lower - 1),
         "guard access/query cost ledger mismatch")
    ordinary = data["ordinary"]
    supported = reason != "stored-response" or lower >= base_lower or q == 127
    need((ordinary["status"] == "supported") == supported, "ordinary query-domain flag mismatch")
    if ordinary["status"] == "supported":
        need(fraction(ordinary["best"]) == oracle["infimum"] and fraction(ordinary["upper"]) == proposed,
             "ordinary-field control failed")
        ordinary_reason = "bf16-qmax127-quantum" if reason == "stored-response" and lower < base_lower else reason
        need(ordinary["lower_reason"] == ordinary_reason
             and ordinary["response_queries"] == int(bool(maximum + radius)) + int(ordinary_reason == "stored-response"),
             "ordinary access/query ledger mismatch")
    else:
        need(ordinary == dict(status="unsupported") and q != 127, "false ordinary-field refusal")
    gaps = []
    for word in words:
        magnitude_word = word & 32767
        gaps.append(min((abs(value(n) - value(magnitude_word)) for n in (magnitude_word - 1, magnitude_word + 1)
                         if 128 <= n < 0x7F80), default=power(-126)))
    need((data["finite_identity"] is not None) == (radius < min(gaps)), "paid finite-source identity flag mismatch")
    if data["finite_identity"] is not None:
        need(fraction(data["finite_identity"]) == actual_error(tuple(value(w) for w in words), q),
             "finite identity error mismatch")


def tilings(options, start=0):
    if start == len(options):
        return [()]
    return [((start, length, q),) + tail for length, q in options[start]
            for tail in tilings(options, start + length)]


def options_for(values, formats, epsilon):
    result = []
    for start in range(len(values)):
        row = [(1, 0)]
        for q, cap in formats:
            for length in range(1, min(cap, len(values) - start) + 1):
                if actual_error(values[start:start + length], q) <= epsilon:
                    row.append((length, q))
        result.append(sorted(row))
    return result


def check_controls(data):
    finite = data["finite"]
    need(finite["source_words"] == [0x42FF] and fraction(finite["radius"]) == F(1, 4)
         and finite["q"] == 127 and finite["brackets"] == [0x42FE, 0x42FF, 0x4300], "finite fixture changed")
    center = value(0x42FF)
    need(value(0x42FE) < center - F(1, 4) and value(0x4300) > center + F(1, 4), "finite brackets failed")
    need(finite["admissible"] == [0x42FF] and list(map(fraction, finite["errors"])) == [F(1, 2)],
         "finite-source counterexample failed")
    oracle = rectangle_oracle((0x42FF,), F(1, 4), 127)
    check_prediction([0x42FF], F(1, 4), 127, finite["continuous"], oracle)
    need(oracle["infimum"] == F(1, 4) and oracle["supremum"] == F(3, 4), "continuous relaxation control")
    heterogeneous = data["heterogeneous"]
    need(len(heterogeneous) == 2, "missing heterogeneous-radius control")
    for row, words, low, high, best in zip(heterogeneous,
            ([0x40E0, 0x40D0], [0x40D0, 0x40E0]), (0x40C0, 0x40D0), (0x40E0, 0x40F0), (F(0), F(1, 2)), strict=True):
        need(row["source_words"] == words and list(map(fraction, row["radii"])) == [F(0), F(1, 2)]
             and row["q"] == 7 and row["brackets"] == [low - 1, high + 1], "heterogeneous fixture changed")
        check_profile(words, 7, row["profile"])
        need(value(low - 1) < value(words[1]) - F(1, 2)
             and value(high + 1) > value(words[1]) + F(1, 2), "heterogeneous finite brackets failed")
        need(len(row["states"]) == 33, "missing finite heterogeneous state")
        errors = []
        for state, second in zip(row["states"], range(low, high + 1), strict=True):
            need(state["source_words"] == [words[0], second], "heterogeneous state inventory changed")
            error = actual_error((value(words[0]), value(second)), 7)
            need(fraction(state["error"]) == error, "heterogeneous direct error mismatch")
            errors.append(error)
        need(min(errors) == fraction(row["best"]) == best and max(errors) == fraction(row["worst"]),
             "heterogeneous extrema mismatch")
        check_prediction(words, F(1, 2), 7, row["uniform_relaxation"], rectangle_oracle(tuple(words), F(1, 2), 7))
    need(heterogeneous[0]["profile"] == heterogeneous[1]["profile"], "position-free collision lost")
    correlated = data["correlated"]
    need((correlated["q"], correlated["capacity"], fraction(correlated["tolerance"]), correlated["packet_lhs_bytes"])
         == (127, 2, F(1, 4), 256), "correlated resource scope changed")
    need(len(correlated["states"]) == 2, "missing correlated state")
    option_tables = []
    for state, words in zip(correlated["states"], ([0x4280, 0x4280, 0x4280, 0x3F00],
                                                  [0x4280, 0x3F00, 0x4280, 0x4280]), strict=True):
        need(state["source_words"] == words, "correlated source changed")
        options = options_for(tuple(value(w) for w in words), [(127, 2)], F(1, 4))
        plans = tilings(options)
        need(state["options"] == encode(options) and state["plans"] == encode(plans)
             and state["optimum"] == min(map(len, plans)) == 3, "correlated actual optimum mismatch")
        option_tables.append(options)
    possible = [sorted(set(option_tables[0][i]) | set(option_tables[1][i])) for i in range(4)]
    guaranteed = [sorted(set(option_tables[0][i]) & set(option_tables[1][i])) for i in range(4)]
    need(correlated["possible"] == encode(possible) and correlated["guaranteed"] == encode(guaranteed)
         and correlated["possible_plans"] == encode(tilings(possible))
         and correlated["guaranteed_plans"] == encode(tilings(guaranteed)), "correlated plan inventory mismatch")
    need((correlated["possible_optimum"], correlated["actual_minimum"], correlated["actual_maximum"],
          correlated["guaranteed_optimum"]) == (2, 3, 3, 4), "correlated optimum mismatch")


def check_resources(rows):
    expected = [(name, words, radius) for name, words in (
        ("half", [0x4280, 0x3F00, 0x4280, 0x3F00]), ("eighth", [0x4280, 0x3E00, 0x4280, 0x3E00]))
        for radius in (F(0), F(1, 16), F(1, 4), F(8))]
    need(len(rows) == len(expected), "missing resource case")
    evidence = []
    for number, (row, (name, words, radius)) in enumerate(zip(rows, expected, strict=True)):
        need((row["name"], row["source_words"], fraction(row["radius"]), fraction(row["tolerance"]), row["packet_lhs_bytes"])
             == (name, words, radius, F(1, 4), 256), "resource fixture changed")
        inventory = [(start, length, q) for start in range(4) for q, cap in ((127, 2), (7, 4))
                     for length in range(1, min(cap, 4 - start) + 1)]
        need(len(row["local"]) == len(inventory), "missing local packet query")
        possible, guaranteed = [[(1, 0)] for _ in range(4)], [[(1, 0)] for _ in range(4)]
        local = {}
        for item, (start, length, q) in zip(row["local"], inventory, strict=True):
            need((item["start"], item["length"], item["q"]) == (start, length, q), "packet binding changed")
            source = tuple(words[start:start + length])
            oracle = rectangle_oracle(source, radius, q)
            check_prediction(source, radius, q, item, oracle)
            evidence.append(dict(id=f"resource/{number}/{start}/{length}/{q}", analysis=oracle))
            local[start, length, q] = item
            if oracle["infimum"] <= F(1, 4):
                possible[start].append((length, q))
            if oracle["supremum"] <= F(1, 4):
                guaranteed[start].append((length, q))
        possible, guaranteed = list(map(sorted, possible)), list(map(sorted, guaranteed))
        pp, gp = tilings(possible), tilings(guaranteed)
        selected = min(pp, key=lambda p: (len(p), p))
        need(row["possible"] == encode(possible) and row["guaranteed"] == encode(guaranteed)
             and row["possible_plans"] == encode(pp) and row["guaranteed_plans"] == encode(gp)
             and row["selected"] == encode(selected), "resource plan inventory mismatch")
        glued = [value(w) for w in words]
        for start, length, q in selected:
            if q:
                glued[start:start + length] = list(map(fraction, local[start, length, q]["witness"]))
        need(glued == list(map(fraction, row["glued_source"])) and all(abs(x - value(w)) <= radius
             for x, w in zip(glued, words, strict=True)), "glued witness mismatch")
        actual = options_for(glued, [(127, 2), (7, 4)], F(1, 4))
        ap = tilings(actual)
        need(row["actual"] == encode(actual) and row["actual_plans"] == encode(ap), "glued actual plans mismatch")
        need(row["lower_count"] == min(map(len, pp)) == row["glued_count"] == min(map(len, ap))
             <= row["upper_count"] == min(map(len, gp)), "box-model count theorem failed")
    return evidence


def rejected(callback, label):
    try:
        callback()
    except ValueError:
        return label
    raise ValueError("corruption was accepted: " + label)


def audit(directory):
    report = json.loads((directory / "report.json").read_text())
    need(report["status"] == "complete" and report["python"] == "3.12.16", "producer incomplete/version changed")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    need(report["revision"] == revision, "canonical source revision mismatch")
    need(report["sources"] == {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
         "executed source hashes changed")
    need(report["claims"] == dict(general_proof_executed=False, novelty=False, target_energy=False,
                                   target_cycles=False, neural_quality=False, finite_extrema_exact=False), "claim scope changed")
    need(set(report["files"]) == {"profiles.json", "predictions.json", "controls.json", "resource.json"},
         "producer file inventory changed")
    for name, metadata in report["files"].items():
        raw = (directory / name).read_bytes()
        need(metadata == dict(bytes=len(raw), sha256=sha256(raw).hexdigest()), "producer table hash mismatch")
    profiles, cases, controls, resources = [json.loads((directory / name).read_text()) for name in
                                           ("profiles.json", "predictions.json", "controls.json", "resource.json")]
    expected_profiles = [(f"{name}/q{q}", words, q) for name, words in FIXTURES for q in (7, 127)]
    expected_profiles += [("even-control", [0x3FF0], 2), ("q1-supremum", [0x3F80], 1)]
    need(len(profiles) == 26, "profile inventory changed")
    for row, (key, words, q) in zip(profiles, expected_profiles, strict=True):
        need((row["key"], row["source_words"], row["q"]) == (key, words, q), "profile fixture changed")
        check_profile(words, q, row["profile"])
        need(row["logical_fields"] == dict(base_errors=len(row["profile"]["base"]["errors"]),
             guard_errors=int(bool(row["profile"]["base"]["maximum"])), source_gap=1), "metadata ledger changed")
    expected_cases = [(f"{name}/q{q}/d{r.numerator}-{r.denominator}", f"{name}/q{q}", words, q, r)
                      for name, words in FIXTURES for q in (7, 127) for r in RADII]
    expected_cases += [("even-control", "even-control", [0x3FF0], 2, F(5, 8)),
                       ("q1-supremum", "q1-supremum", [0x3F80], 1, F(1, 16))]
    need(len(cases) == 146, "continuous case inventory changed")
    evidence = []
    for case, (identifier, key, words, q, radius) in zip(cases, expected_cases, strict=True):
        need((case["id"], case["profile_key"], case["source_words"], case["q"], fraction(case["radius"]))
             == (identifier, key, words, q, radius), "continuous fixture changed")
        oracle = rectangle_oracle(tuple(words), radius, q)
        check_prediction(words, radius, q, case, oracle)
        evidence.append(dict(id=identifier, analysis=oracle))
    need(evidence[-2]["analysis"]["supremum"] == F(1, 2), "even-q counterexample missing")
    need(not evidence[-1]["analysis"]["supremum_attained"], "q1 open supremum mistaken for maximum")
    check_controls(controls)
    evidence.extend(check_resources(resources))
    expected_counts = dict(main_cases=144, continuous_cases=146, profiles=26, finite_counter_states=1,
                           heterogeneous_states=66, correlated_states=2, resource_cases=8,
                           resource_packet_cases=len(evidence) - 146)
    need(report["counts"] == expected_counts, "producer counts changed")
    corrupt_profile = deepcopy(profiles[2]["profile"])
    corrupt_profile["guard"] += 1
    corrupt_case = deepcopy(cases[6])
    corrupt_case["envelope"]["best"] = encode(fraction(corrupt_case["envelope"]["best"]) + 1)
    analysis = evidence[-1]["analysis"]
    scale = next(s for s in analysis["scales"] if any(b["interval"] is not None for b in s["branches"]))
    branch = deepcopy(next(b for b in scale["branches"] if b["interval"] is not None))
    branch["anchor"] = len(scale["base"])
    corrupt_controls = deepcopy(controls)
    corrupt_controls["correlated"]["actual_minimum"] = 2
    rejections = [
        rejected(lambda: check_profile(profiles[2]["source_words"], profiles[2]["q"], corrupt_profile), "guard-word"),
        rejected(lambda: check_prediction(cases[6]["source_words"], fraction(cases[6]["radius"]), cases[6]["q"],
                                         corrupt_case, evidence[6]["analysis"]), "false-extremum"),
        rejected(lambda: check_anchor_binding(branch, scale["base"], scale["exponent"], analysis["q"]), "strict-anchor-binding"),
        rejected(lambda: check_controls(corrupt_controls), "correlated-optimum"),
    ]
    forbidden = ("guarded_dyadic_profiles", "dyadic_error_profiles", "probe_quantizer_error_envelopes",
                 "audit_native_grouping", "native_grouping")
    imports = {name: name in sys.modules for name in forbidden}
    need(not any(imports.values()), "oracle imported an implementation/old oracle")
    result = dict(status="complete", revision=revision, counts=expected_counts,
                  oracle_records=len(evidence), oracle_scales=sum(len(r["analysis"]["scales"]) for r in evidence),
                  oracle_branches=sum(len(s["branches"]) for r in evidence for s in r["analysis"]["scales"]),
                  corruptions_rejected=rejections, forbidden_imports=imports,
                  source_model="continuous independent equal-radius box; separate finite/nonuniform/correlated controls",
                  hardware_claim=False, novelty_claim=False, general_proof_executed=False)
    (directory / "oracle.json").write_text(json.dumps(encode(evidence), separators=(",", ":")) + "\n")
    result["oracle_sha256"] = sha256((directory / "oracle.json").read_bytes()).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory.resolve()
    directory.relative_to(ROOT / "results")
    result = dict(status="running")
    try:
        result = audit(directory)
    except Exception as error:
        result.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
