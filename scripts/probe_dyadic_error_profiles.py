"""Preserve the complete frozen late-tolerance profile experiment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess

from dyadic_error_profiles import (
    ErrorProfile, covering_exponent, exponent_window, merge, residual_word,
    singleton, summarize,
)

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "scripts/dyadic_error_profiles.py", "scripts/probe_dyadic_error_profiles.py",
    "scripts/audit_dyadic_error_profiles.py", "scripts/research_log_capsule.py",
    "tests/test_dyadic_error_profiles.py", ".github/workflows/dyadic-error-profile.yml",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def direct(source, qmax):
    maximum = max((word & 0x7FFF for word in source), default=0)
    if not maximum:
        return ErrorProfile(qmax, 0, ())
    lower, upper = exponent_window(maximum, qmax)
    return ErrorProfile(qmax, maximum,
                        tuple(max(residual_word(word, a) for word in source)
                              for a in range(lower, upper)))


def scalar_table():
    rows = []
    sources = [0, *range(0x0080, 0x7F80)]
    for qmax in (7, 127):
        paired = []
        for word in sources:
            positive = singleton(word, qmax)
            negative = singleton(word | 0x8000, qmax)
            require(positive == negative, "sign symmetry failed")
            paired.append([word, word | 0x8000, positive.lower, positive.upper,
                           list(positive.errors)])
        rows.append(dict(qmax=qmax, rows=paired))
    return dict(schema="sign-paired complete profiles", groups=rows)


def balanced(source, qmax, start=0):
    if len(source) == 1:
        profile = singleton(source[0], qmax)
        return dict(start=start, stop=start + 1, profile=profile.as_dict())
    middle = len(source) // 2
    left = balanced(source[:middle], qmax, start)
    right = balanced(source[middle:], qmax, start + middle)
    left_profile = ErrorProfile(qmax, left["profile"]["maximum"], tuple(left["profile"]["errors"]))
    right_profile = ErrorProfile(qmax, right["profile"]["maximum"], tuple(right["profile"]["errors"]))
    profile = merge(left_profile, right_profile)
    return dict(start=start, stop=start + len(source), profile=profile.as_dict(),
                left=left, right=right)


def merge_cases():
    mixed = [0, 0x3F80, 0xBF80, 0x4280, 0xC280, 0x3E00,
             0xBE40, 0x3F90, 0x40E0, 0xC0E0, 0x42FE, 0xC2FE]
    bank = [("signed-zero", [0, 0x8000]), ("mixed", mixed),
            ("reverse", list(reversed(mixed))),
            ("magnitude-order", sorted(mixed, key=lambda x: x & 0x7FFF)),
            ("changing-maxima", [0x0081, 0x3F80, 0x8081, 0x7F7F, 0xFF7F, 0x0101]),
            ("padded128", mixed + [0] * (128 - len(mixed)))]
    bank.extend(("prefix-" + str(n), mixed[:n]) for n in range(1, len(mixed) + 1))
    cases = []
    for qmax in (7, 127):
        for name, source in bank:
            current = ErrorProfile(qmax, 0, ())
            states = [current.as_dict()]
            costs = []
            for word in source:
                value = singleton(word, qmax)
                current = merge(current, value)
                states.append(current.as_dict())
                h = len(current.errors)
                costs.append(dict(source_residual_evaluations=len(value.errors),
                                  merge_response_requests=2 * h,
                                  merge_response_comparisons=h,
                                  source_maximum_comparisons=1,
                                  merge_window_evaluation_upper_bound=2 + 6 * h,
                                  profile_error_fields_written=h + len(value.errors)))
            suffix = ErrorProfile(qmax, 0, ())
            suffixes = [suffix.as_dict()]
            for word in reversed(source):
                suffix = merge(singleton(word, qmax), suffix)
                suffixes.append(suffix.as_dict())
            reference = direct(source, qmax)
            require(current == suffix == reference, "merge order changed the response")
            queries = []
            if reference.maximum:
                for a in range(reference.lower, reference.upper + 2):
                    answer = current.response(a)
                    expected = max(residual_word(word, a) for word in source)
                    require(answer == expected, "direct query mismatch")
                    queries.append([a, answer])
                try:
                    current.response(current.lower - 1)
                except ValueError:
                    pass
                else:
                    raise ValueError("unsupported finer query silently accepted")
            cases.append(dict(name=name, qmax=qmax, source=source, profile=reference.as_dict(),
                              prefixes=states, suffixes=suffixes, costs=costs,
                              tree=balanced(source, qmax), queries=queries))
    return cases


def contexts():
    cases = []
    for mask in range(128):
        source = [0x4280] + [((126 + k) << 7) if mask & (1 << k) else 0
                              for k in range(7)]
        source += [0] * (128 - len(source))
        profile = summarize(source)
        queries = []
        for k in range(7):
            anchor = 0x42FE + (k << 7)
            combined = merge(profile, singleton(anchor))
            a = covering_exponent(combined.maximum, 127)
            tolerance = (125 + k) << 7
            answer = combined.response(a)
            expected = not bool(mask & (1 << k))
            require(a == k and (answer <= tolerance) == expected, "late query lost a source bit")
            queries.append(dict(k=k, anchor=anchor, profile=combined.as_dict(), exponent=a,
                                tolerance=tolerance, error=answer, accepted=answer <= tolerance))
        cases.append(dict(mask=mask, source=source, profile=profile.as_dict(), queries=queries))
    return cases


def controls():
    late = []
    for source in ([0x40E0, 0x3E00], [0x40E0, 0x3E40]):
        profile = summarize(source, 7)
        safe = max(a for a in range(profile.lower, profile.upper)
                   if profile.response(a) <= 0x3E80)
        error = profile.response(0)
        late.append(dict(source=source, profile=profile.as_dict(), fixed_tolerance=0x3E80,
                         maximum=profile.maximum, safe_exponent=safe,
                         later_tolerance=0x3E00, exponent=0, error=error,
                         accepted=error <= 0x3E00))
    positional = []
    for source in ([0x40E0, 0x3F90], [0x3F90, 0x40E0]):
        full = summarize(source, 7)
        selected = singleton(source[0], 7)
        a = covering_exponent(selected.maximum, 7)
        error = selected.response(a)
        positional.append(dict(source=source, profile=full.as_dict(), selected=[0],
                               selected_profile=selected.as_dict(), exponent=a,
                               tolerance=0x3D80, error=error, accepted=error <= 0x3D80))
    profile = summarize([0x40E0, 0x3F90], 7)
    weak = dict(source=[0x40E0, 0x3F90], q=7, exponent=0, tolerance=0x3E80,
                error=profile.response(0), direct_accepted=profile.response(0) <= 0x3E80,
                exactness_accepted=profile.response(0) == 0,
                blanket_half_step_accepted=0x3F00 <= 0x3E80)
    require(late[0]["safe_exponent"] == late[1]["safe_exponent"] == 0, "fixed-budget collision failed")
    require(late[0]["accepted"] and not late[1]["accepted"], "late budget did not separate")
    require(positional[0]["profile"] == positional[1]["profile"], "positional profiles differ")
    require(positional[0]["accepted"] and not positional[1]["accepted"], "position limitation missing")
    return dict(late_tolerance=late, positional=positional, weak_controls=weak)


def run(output):
    output = output.resolve()
    output.relative_to(ROOT / "results")
    require(not subprocess.check_output(["git", "-c", "index.threads=1", "-c",
                "core.preloadIndex=false", "status", "--porcelain"], cwd=ROOT), "commit source first")
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", python=platform.python_version(),
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                  sources={name: sha256((ROOT / name).read_bytes()).hexdigest() for name in FILES},
                  claims=dict(general_proof_executed=False, novelty=False, neural_quality=False,
                              target_energy=False, target_cycles=False, operand_reconstruction=False))
    try:
        table = scalar_table()
        for name, value in [("scalar_profiles.json", table)]:
            (output / name).write_text(json.dumps(value, separators=(",", ":")) + "\n")
        scalar_rows = sum(len(group["rows"]) for group in table["groups"])
        scalar_fields = sum(len(row[4]) for group in table["groups"] for row in group["rows"])
        del table
        merges = merge_cases()
        queries = contexts()
        pieces = {"merges.json": merges, "contexts.json": queries, "controls.json": controls()}
        for name, value in pieces.items():
            (output / name).write_text(json.dumps(value, separators=(",", ":")) + "\n")
        report.update(status="complete", counts=dict(source_words=65026, checked_profiles=2 * scalar_rows,
                      factorized_rows=scalar_rows, factorized_error_fields=scalar_fields,
                      merge_cases=len(merges), streaming_updates=sum(len(row["source"]) for row in merges),
                      context_masks=len(queries), context_queries=sum(len(row["queries"]) for row in queries)))
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["files"] = {p.name: dict(bytes=p.stat().st_size, sha256=sha256(p.read_bytes()).hexdigest())
                           for p in sorted(output.glob("*.json")) if p.name != "report.json"}
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
