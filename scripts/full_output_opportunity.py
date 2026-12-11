"""Complete-output ideal-norm controls and explicitly priced prefix scenarios."""

from itertools import product
from types import SimpleNamespace

import numpy as np

from bernoulli_mgf import grouped_proxies, receiver_profile
from probe_conditional_moment_headroom import collect
from probe_saved_retirement import BIASES, GAMMAS, METHODS, radii
from retirement_headroom import acceptance_bounds, admission_regions


BITS = (4, 6, 8)
BUDGETS = (0.005, 0.01, 0.02, 0.05)
RISKS = (0.05, 0.01, 0.001)
SLOTS = (24, 96)
PRICES = (1.0, 1.25, 1.5)
CONFIGURATIONS = [dict(gamma=g, bias=b, alpha=a, method=m)
                  for g, b, a, m in product(GAMMAS, BIASES, RISKS, METHODS)]


def receiver_metadata(weight):
    gram = weight @ weight.T
    return dict(gamma_gershgorin=float(np.abs(gram).sum(axis=1).max()),
                gamma_spectral_numerical=float(np.linalg.eigvalsh(gram)[-1]))


def evaluate(values, weight):
    rows, reduction = values.shape
    metadata = dict(selected_matrix_shape=[rows, reduction, len(weight)], **receiver_metadata(weight))
    sizes = np.array([min(256, reduction - k) for k in range(0, reduction, 256)])
    diagonal = (weight**2).sum(axis=0)
    statistics = [collect(values, weight, diagonal, bits) for bits in BITS]
    moment = {key: np.stack([s[key] for s in statistics]) for key in statistics[0]
              if key != "probability_identity"}
    source = grouped_proxies(moment, sizes)
    profiles = {}
    for gamma in GAMMAS:
        for method in ("hoeffding", "hull"):
            for name, value in receiver_profile(source[method], metadata["gamma_" + gamma]).items():
                profiles[f"{gamma}_{method}_{name}"] = value
    row_radii, cohort_radii = radii(SimpleNamespace(
        moments=moment, moment_record=metadata, group_sizes=sizes
    ), profiles, CONFIGURATIONS)
    reference = np.square(values @ weight.T).sum(axis=1)
    arrays = dict(**moment, **profiles, reference_squared=reference,
                  row_radii_squared=row_radii, cohort_radii_squared=cohort_radii,
                  region_rows=np.swapaxes(admission_regions(row_radii, reference, BUDGETS), 0, 1),
                  region_cohorts=np.swapaxes(admission_regions(cohort_radii, reference.sum(), BUDGETS), 0, 1))
    metadata.update(valid_group_sizes=sizes.tolist(), probability_identities=[s["probability_identity"] for s in statistics])
    return metadata, arrays


def prefix_service(shape, slots):
    rows, reduction, columns = shape
    if min(shape) < 1 or not 0 < slots < 128:
        raise ValueError("Positive complete dimensions and 1..127 probe slots required")
    panels = (columns + 127) // 128
    observed = (columns + slots + 127) // 128
    high_k, low_k = (reduction + 127) // 128, (reduction + 255) // 256
    return dict(high_issues=rows * panels * high_k, cheap_issues=rows * panels * low_k,
                first_low_issues=rows * low_k, accepted_low_issues=rows * observed * low_k,
                high_panels=panels, accepted_low_panels=observed,
                original_bf16_source_bytes=2 * rows * reduction,
                int8_carrier_source_bytes=rows * reduction,
                fixed_w8_live_weight_bytes=columns * reduction,
                additional_probe_weight_bytes=slots * reduction,
                fp32_real_result_bytes=4 * rows * columns,
                fp32_first_panel_return_bytes=4 * rows * 128,
                fp32_accepted_return_bytes=4 * rows * observed * 128)


def ideal_prefix_cost(regions, alpha, shape, slots, price):
    service = prefix_service(shape, slots)
    accepted = service["accepted_low_issues"] / service["high_issues"]
    rejected = price + service["first_low_issues"] / service["high_issues"]
    if accepted > rejected:
        raise ValueError("This prescreen requires cost nonincreasing with acceptance")
    lower, upper = acceptance_bounds(regions, alpha)
    return rejected + (accepted - rejected) * upper, rejected + (accepted - rejected) * lower


def costs(arrays, shape):
    output = {}
    for level in ("row", "cohort"):
        result = np.empty((len(SLOTS), len(PRICES), 2, 72, 4, 3))
        regions = arrays["region_rows" if level == "row" else "region_cohorts"]
        for s, slots in enumerate(SLOTS):
            for p, price in enumerate(PRICES):
                for c, config in enumerate(CONFIGURATIONS):
                    for side, value in enumerate(ideal_prefix_cost(regions[c], config["alpha"], shape, slots, price)):
                        result[s, p, side, c] = value.mean(axis=-1) if level == "row" else value
        output[level + "_costs"] = result
    return output
