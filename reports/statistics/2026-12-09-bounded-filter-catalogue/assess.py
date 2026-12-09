"""Count actual selected-source activity and expose unpriced full-menu costs."""

from collections import Counter
import argparse
import gzip
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent


def canonical(values):
    first = next(value for value in values if value)
    return tuple(value if first > 0 else -value for value in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    catalogue = json.loads((HERE / "catalogue.json").read_text())
    algorithms = catalogue["algorithms"]
    old = [row for row in algorithms if "previous_name" in row]
    extra = [row for row in algorithms if "previous_name" not in row]
    assert len(old) == 6 and len(extra) == 40
    assert all(row["source_additions_per_lane"] == 3 and row["output_contributions"] == 7 for row in extra)
    old_forms = {tuple(form) for row in old for form in row["unique_source_forms"]}
    all_forms = {tuple(form) for row in algorithms for form in row["unique_source_forms"]}
    old_banks = {tuple(form) for row in old for form in row["weight_banks"]}
    all_banks = {tuple(form) for row in algorithms for form in row["weight_banks"]}
    summaries = []
    with zipfile.ZipFile(HERE / "row-plans.zip") as archive:
        for dataset in ("sana", "wan"):
            report = json.loads(gzip.decompress((HERE / f"results/{dataset}-public.json.gz").read_bytes()))
            form_index = {tuple(form): i for i, form in enumerate(report["forms"])}
            histogram = Counter()
            activity = Counter()
            for row in report["operators"]:
                with np.load(BytesIO(archive.read(f"{dataset}/public/{row['arrays']}"))) as arrays:
                    improved = arrays["improved_over_previous"]
                    chosen = arrays["catalogue_argmin"]
                    for i, algorithm in enumerate(algorithms):
                        mask = improved & (chosen == i)
                        if not mask.any():
                            continue
                        assert "previous_name" not in algorithm
                        panels = row["panels"]
                        costs = arrays["algorithm_costs"][i]
                        previous = arrays["previous_with_four"]
                        for before in range(7):
                            for after in range(6):
                                count = int((mask & (previous == before) & (costs == after)).sum())
                                if count:
                                    histogram[(before, after)] += count * panels
                        for term in algorithm["terms"]:
                            maximum = arrays["form_maximums"][form_index[canonical(term["source"])]]
                            active = mask & (maximum != 0)
                            activity["active_output_contributions_n128"] += int(active.sum()) * sum(map(abs, term["output"])) * panels
                        activity["improved_rows"] += int(mask.sum())
                        activity["improved_rows_n128"] += int(mask.sum()) * panels
                        activity["nominal_source_additions_scalar"] += int(mask.sum()) * algorithm["source_additions_per_lane"] * 256
                        activity["selected_products_n128"] += int(costs[mask].sum()) * panels
                        activity["previous_products_n128"] += int(previous[mask].sum()) * panels
            summaries.append(dict(dataset=dataset, weighted_before_after_histogram={str(key): value for key, value in sorted(histogram.items())}, activity=dict(activity)))
    reservations = []
    for k in (128, 256):
        for label, forms, banks in (("previous-six", old_forms, old_banks), ("all-46", all_forms, all_banks)):
            source_bytes = len(forms) * 512 * k
            bank_bytes = len(banks) * k * 128
            reservations.append(dict(menu=label, k=k, m=512, source_slots=len(forms), banks=len(banks),
                                     byte_source_slots=source_bytes, byte_banks=bank_bytes,
                                     subtotal=source_bytes + bank_bytes, fits_2mib=source_bytes + bank_bytes <= 2**21))
    result = dict(
        status="complete", additional_source_forms=sorted(all_forms - old_forms),
        additional_weight_banks=sorted(all_banks - old_banks), summaries=summaries,
        static_all_resident_reservations=reservations,
        limits=[
            "Algebraic activity and hypothetical static reservations, not physical bank traces or energy.",
            "Nominal additions do not subtract zero-form cancellations; shifts, observers and writes remain extra.",
            "Output contributions count nonzero terms before reconstruction CSE; a fused design may reduce traffic.",
            "Source additions are shared across N panels; output contributions and products are N128 weighted.",
            "M512 is a reservation example, not the native sampled-row geometry or a required array dimension.",
            "Static reservations allocate every form, even when a row's narrow-domain guard rejects it; scheduling can reuse slots.",
        ],
    )
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
