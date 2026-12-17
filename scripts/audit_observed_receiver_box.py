"""Audit post-output certificates and realistic recourse coordinates."""

import argparse
from collections import Counter
import gzip
from functools import partial
from itertools import groupby, product
import json
from pathlib import Path

from learned_observed_receiver_inputs import gemm, sana, wan
from observed_receiver_box import controls
from receiver_postcheck_replay import DIVISORS, ENCODINGS, assess, replay


ROOT = Path(__file__).resolve().parents[1]
# Only fixture-compatible cases are pooled. SANA panels contain sparse
# captured fragments and are not an end-to-end N128 timing claim.
BATCHES = (1, 2, 4, 8)
CAPACITIES = (8192, 32768, 131072)
RATES = ((512, 128), (2048, 512))


def quality(rows):
    counts, records = Counter(), []
    for case, evaluation in rows:
        mode_data = []
        for mode, entries in evaluation.items():
            for (packing, receiver, divisor), debt in entries.items():
                key = f'{case["domain"]}/{mode}/{packing}/{receiver}/{divisor}'
                counts[f"{key}/cases"] += 1
                counts[f"{key}/oracle"] += int(debt.truth <= 0)
                counts[f"{key}/joint"] += int(debt.joint <= 0)
                counts[f"{key}/separate"] += int(debt.separate <= 0)
                if debt.prospective is not None:
                    counts[f"{key}/precheck-available"] += 1
                    counts[f"{key}/precheck-excludes"] += int(debt.prospective > 0)
                mode_data.append((mode, packing, receiver, divisor, debt.truth, debt.joint, debt.separate, debt.prospective))
        records.append(dict(domain=case["domain"], identity=case["identity"], unit=case["unit"], debt=mode_data))
    return counts, records


def model(rows):
    cohorts = []
    for (_, key), paired in groupby(rows, key=lambda row: (row[0]["domain"], row[0]["identity"][0])):
        sequence = list(paired)
        first, available = sequence[0]
        menus = tuple(available)
        keys = tuple(available[menus[0]])
        trials = []
        selective = []
        screened = []
        for mode, key, checkpoint, cap, rates, field in product(menus, keys, BATCHES, CAPACITIES,
                                                               RATES, ("joint", "separate")):
            result = replay(sequence, mode, key, field, checkpoint, cap, rates)
            trials.append((mode, key, checkpoint, cap, rates, field, result))
            if mode != "wide" and key[0] in ("e8", "fine8") and field == "joint" and checkpoint > 1:
                result = replay(sequence, mode, key, field, checkpoint, cap, rates, selective=True)
                selective.append((mode, key, checkpoint, cap, rates, field, result))
            if (first["domain"] in ("sana", "wan") and mode != "wide" and key[0] in ("e8", "fine8")
                    and key[1] == "local" and field == "joint"):
                result = replay(sequence, mode, key, field, checkpoint, cap, rates, precheck=True)
                screened.append((mode, key, checkpoint, cap, rates, field, result))
        cohorts.append(dict(domain=first["domain"], region=first["identity"][0], samples=len(sequence),
                            policy_results=trials, selective_results=selective, screened_results=screened))
    return cohorts


def run():
    controls_checked = controls()
    cases = []
    for generator in (sana, wan, gemm, partial(gemm, fixed=True)):
        data = [(row, assess(row)) for row in generator()]
        cases.extend(data)
        print(f'{data[0][0]["domain"]}: {len(data)} learned operand cases', flush=True)
    observed = [count for domain, count in sorted(Counter(case["domain"] for case, _ in cases).items())]
    assert observed == [24, 24, 48, 6]
    counters, records = quality(cases)
    return dict(control_checks=controls_checked, counters=counters, records=records, checkpoints=model(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT / "results")
    result = run()
    args.output.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    (args.output / "report.json.gz").write_bytes(gzip.compress(payload, mtime=0))
    print(f'{result["control_checks"]} independent controls across {len(result["records"])} learned cases', flush=True)


if __name__ == "__main__":
    main()
