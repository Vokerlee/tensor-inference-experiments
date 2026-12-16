"""Stop directional acquisition when the fixed-rank issue count is certified."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data/archived-grn-selective-directions-20261216/protocol.json"
PARENT = ROOT / "data/archived-grn-fc2-credit-20261216/protocol.json"
REPORTS = ROOT / "reports/statistics"
INPUTS = {label: REPORTS / f"2026-12-16-archived-grn-{name}-credit/evidence.zip"
          for label, name in (("exact", "fc2"), ("spectral", "spectral"), ("directions", "directional"))}


def load_reports():
    reports = {}
    for label, source in INPUTS.items():
        with ZipFile(source) as evidence:
            reports[label] = json.loads(gzip.decompress(evidence.read("summary.json.gz")))
    assert reports["spectral"]["parent_sha256"] == sha256(INPUTS["exact"].read_bytes()).hexdigest()
    assert reports["directions"]["spectral_sha256"] == sha256(INPUTS["spectral"].read_bytes()).hexdigest()
    return reports


def divide_up(numerator, denominator):
    return -(-numerator // denominator)


def affordable(costs, allowance):
    selected = []
    for cost, index in sorted((cost, index) for index, cost in enumerate(costs)):
        if cost > allowance:
            break
        allowance -= cost
        selected.append(index)
    return selected


def conditional_lower(energy, upper, current_tail, final_tail, divisor):
    return max(divide_up(final_tail * energy, divisor),
               upper - divide_up((current_tail - final_tail) * energy, divisor))


def acquire(rows, allowance, ranks, tails, divisor, strategy):
    final = ranks[-1]
    current = [0] * len(rows)
    upper = [row["int16_frame"]["0"] for row in rows]
    lower = [conditional_lower(row["energy"], bound, tails[0], tails[final], divisor)
             for row, bound in zip(rows, upper, strict=True)]
    trace = []

    def advance(index, rank):
        row = rows[index]
        current[index] = rank
        upper[index] = row["int16_frame"][str(rank)]
        optimistic = conditional_lower(row["energy"], upper[index], tails[rank], tails[final], divisor)
        lower[index] = max(lower[index], optimistic)
        trace.append([index, rank, lower[index], upper[index]])

    if strategy == "zero_rank_screen":
        if len(affordable(upper, allowance)) < len(affordable(lower, allowance)):
            for index in range(len(rows)):
                advance(index, final)
    else:
        while True:
            accepted = affordable(upper, allowance)
            optimistic = affordable(lower, allowance)
            if len(accepted) == len(optimistic):
                break
            index = min((i for i in optimistic if current[i] < final),
                        key=lambda i: (lower[i], current[i], i))
            rank = ranks[ranks.index(current[index]) + 1]
            advance(index, rank)
    chosen = affordable(upper, allowance)
    return {"trace": trace, "queries": sum(current), "chosen": chosen}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    target = parser.parse_args().output
    raw = PROTOCOL.read_bytes()
    protocol = json.loads(raw)
    parent = json.loads(PARENT.read_bytes())
    reports = load_reports()
    assert protocol["coefficient_control"] == "int16_frame"
    assert protocol["scale_controls"] == ["exact", "coordinate1"]
    assert protocol["policies"] == ["fixed_rank", "zero_rank_screen", "certificate_guided"]
    ranks = protocol["ranks"]
    totals = Counter()
    cases = []
    for original, spectral, directional in zip(*(reports[name]["layers"] for name in INPUTS), strict=True):
        block = original["block"]
        assert block == spectral["block"] == directional["block"]
        prepared = directional["descriptor"]
        tails = [*prepared["major"], 0]
        start = 0
        for cohort in parent["spatial_cohorts"]:
            end = start + len(cohort)
            rows = directional["rows"][start:end]
            scales = {"exact": sum(row["reference"] for row in original["rows"][start:end]),
                      "coordinate1": sum(row["lower_reference"]["1"] for row in spectral["rows"][start:end])}
            for scale, value in scales.items():
                for k in parent["tolerance_divisors"]:
                    allowance = value // k**2
                    for stop, final in enumerate(ranks[1:], start=1):
                        label = f"{scale}/{k}/{final}"
                        chosen = affordable([row["int16_frame"][str(final)] for row in rows], allowance)
                        totals[label + "/savings"] += len(chosen)
                        totals[label + "/fixed_rank"] += len(rows) * final
                        policies = {}
                        for strategy in ("zero_rank_screen", "certificate_guided"):
                            result = acquire(rows, allowance, ranks[:stop + 1], tails, prepared["frame_lower"], strategy)
                            assert len(result["chosen"]) == len(chosen)
                            totals[f"{label}/{strategy}"] += result["queries"]
                            policies[strategy] = result
                        cases.append({"block": block, "positions": cohort, "scale": scale, "k": k,
                                      "rank": final, "savings": len(chosen), "policies": policies})
            start = end
    target.mkdir(parents=True, exist_ok=False)
    result = {"protocol_sha256": sha256(raw).hexdigest(), "cases": cases, "totals": totals}
    (target / "summary.json.gz").write_bytes(gzip.compress(json.dumps(result, sort_keys=True).encode(), mtime=0))
    print(f"Computed {len(cases)} bounded query schedules", flush=True)


if __name__ == "__main__":
    main()
