"""Transfer signed receiver admission to a learned dense projection."""

from hashlib import sha256
import json

from learned_gemm_causal_scales import (
    PROTOCOL, captured, compile_kernel, dot, exact_norm_accept, output,
)
from ltx_resident_context_replay import GEMM, parent
from parametric_receiver_admission import (
    budget_coefficients, covered, minimum_bins, pair_gram, rational_point, tolerance_resolution, value_sign,
)


def project_budget(reference, outputs, stride, denominators):
    gram = pair_gram(reference, stride)
    negative = tuple(-value for value in gram)
    assert covered((negative,), -1, 1, strict=True)
    errors = {mode: pair_gram([a - b for a, b in zip(actual, reference, strict=True)], stride)
              for mode, actual in outputs.items()}
    decisions = []
    for denominator in denominators:
        budgets = {mode: budget_coefficients(gram, error, denominator) for mode, error in errors.items()}
        before = [mode for mode, coeffs in budgets.items() if covered((coeffs,), -1, 1)]
        sign_hint = [any(covered((coeffs,), low, high) for coeffs in budgets.values())
                     for low, high in ((-1, 0), (0, 1))]
        false_endpoint = [mode for mode, coeffs in budgets.items() if mode not in before
                          and all(value_sign(coeffs, rational_point(t)) <= 0 for t in (-1, 1))]
        late = covered(tuple(budgets.values()), -1, 1)
        assert not before or all(sign_hint)
        assert not all(sign_hint) or late
        bins = minimum_bins(tuple(budgets.values()), -1, 1)
        assert late == (bins is not None)
        decisions.append(dict(denominator=denominator, before=before, sign_hint=all(sign_hint), bins=bins,
                              late=late, false_endpoint=false_endpoint))
    return dict(reference=gram, errors=errors, decisions=decisions, continuous=tolerance_resolution(gram, errors))


def gemm(denominators):
    saved, identity = parent(GEMM, "learned-gemm-causal-scales.json.gz")
    protocol = PROTOCOL.read_bytes()
    assert sha256(protocol).hexdigest() == saved["sha"]
    weights, inputs, bias, epsilon, source = captured(json.loads(protocol))
    assert source == saved["source"] and source["layer"] == "stages.1.blocks.0.mlp.fc2"
    by_mode = {(record["row"], record["mode"]): record for record in saved["rows"] if record["width"] == 23}
    kernels = {name: compile_kernel(weights, name) for name in ("block", "lane")}
    rows = []
    for index, input_ in enumerate(inputs):
        reference = [dot(row, input_) + offset for row, offset in zip(weights, bias, strict=True)]
        outputs = {}
        for mode, kernel in kernels.items():
            previous = by_mode[index, mode]
            actual = output(kernel, input_, previous["solution"], bias)
            assert [exact_norm_accept(reference, actual, epsilon, k) for k in (16, 32, 64)] == previous["passes_original"]
            outputs[f"{mode}23"] = actual
        capped = saved["capped"]["rows"][index]["choices"]["uniform"]
        outputs["lane22-capped"] = output(kernels["lane"], input_, capped["solution"], bias, capped["caps"])
        assert [exact_norm_accept(reference, outputs["lane22-capped"], epsilon, k)
                for k in (16, 32, 64)] == capped["passes_original"]
        rows.append(dict(row=index, adjacent=project_budget(reference, outputs, 1, denominators),
                         halves=project_budget(reference, outputs, 64, denominators)))
    assert len(rows) == 48
    return dict(source=identity, rows=rows)
