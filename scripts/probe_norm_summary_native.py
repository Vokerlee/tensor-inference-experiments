"""Retain the fixed upward-binary32 envelope and staging protocol."""

import argparse
from pathlib import Path
import platform

from experiment_evidence import save_report, source_provenance
from norm_summary_native import EDGE_WORDS, GAMMA, INF, TWO, family, multiply, operation, units149, upward298


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("norm_summary_native.py", "probe_norm_summary_native.py", "audit_norm_summary_native.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    directory = parser.parse_args().output
    directory.resolve().relative_to(ROOT / "results")
    directory.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, status="running", provenance=source_provenance(ROOT, SOURCES),
                  python=platform.python_version(), edge_words=list(EDGE_WORDS), operations=[],
                  families=[], controls={}, failures=[])
    for kind in ("add", "multiply"):
        for left in EDGE_WORDS:
            for right in EDGE_WORDS:
                a, b = units149(left), units149(right)
                exact = (a + b) << 149 if kind == "add" else a * b
                result = operation(kind, left, right)
                twice_exact, scaled_result = upward298(exact << 1), multiply(TWO, result)
                record = dict(kind=kind, left=left, right=right, result=result,
                              exact_units298=str(exact), twice_exact=twice_exact,
                              scaled_result=scaled_result, dyadic_bound=twice_exact <= scaled_result)
                report["operations"].append(record)
                if not record["dyadic_bound"]:
                    report["failures"].append(record)
    for name in ("small-old", "small-new", "overflow"):
        case = family(name)
        report["families"].append(case)
        if not (case["base"]["dyadic_bound"] and case["early"]["dyadic_bound"]
                and case["late_safe"] and case["early_safe"] and case["bf16_entries"]):
            report["failures"].append(name)
        if name == "overflow":
            valid = (case["base"]["grouped"] == case["late"]["grouped"] == INF
                     and case["base"]["T"] < INF and case["early"]["grouped"] < INF
                     and not case["late"]["factor_two"])
        else:
            valid = case["late"]["headroom"] and case["late"]["factor_two"]
        if not valid:
            report["failures"].append([name, "fixed prediction"])
    z = 0x7F000000
    scaled = multiply(TWO, z)
    report["controls"]["overflow"] = dict(z=z, gamma=GAMMA, scaled_z=scaled,
        late=multiply(GAMMA, scaled), scaled_early=multiply(TWO, multiply(GAMMA, z)))
    report["controls"]["underflow"] = dict(eta=1, rho=0x3FC00000,
        rounded_product=multiply(1, 0x3FC00000), comparison_numerator=3, comparison_denominator=2)
    report["status"] = "invalid" if report["failures"] else "complete"
    save_report(directory / "report.json", report)
    print(dict(status=report["status"], operations=len(report["operations"]),
               families=len(report["families"]), controls=report["controls"], failures=report["failures"]), flush=True)
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
