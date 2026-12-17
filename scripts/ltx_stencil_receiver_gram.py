"""Compare sampled im2col and Winograd errors over a family of graph continuations."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from audit_ltx_lowering_deadline import compare, load, variants
from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, SCHEMES
from ltx_norm2_lowering_comparison import EPSILON, load_norm_operator, norm_sources


# Orthonormal spatial basis, ordered as mean, horizontal, vertical, diagonal.
HAAR = np.array(((1, 1, 1, 1), (-1, 1, -1, 1), (-1, -1, 1, 1),
                 (1, -1, -1, 1)), dtype=np.float64) / 2
PROFILE = tuple(product((1, 4), (2**14, 2**16, 2**21), ("local", "external")))
DIVISORS = (32, 64, 128)


def patches(values):
    """Take the eight nonoverlapping 2x2 spatial patches in a 2x4x4 region."""
    channels = values.shape[0]
    return values.reshape(channels, 2, 2, 2, 2, 2).transpose(0, 1, 2, 4, 3, 5).reshape(-1, 4)


def rms_norm(values):
    return values / np.sqrt(np.mean(values**2, axis=0) + EPSILON)


def compare_grams(reference, direct, winograd):
    reference, direct, winograd = map(patches, (reference, direct, winograd))
    errors = (direct - reference, winograd - reference)
    grams = [item.T @ item for item in (reference, *errors)]
    reference_gram, direct_gram, winograd_gram = grams
    delta = winograd_gram - direct_gram
    in_basis = HAAR @ delta @ HAAR.T
    tolerance = 1e-10 * max(np.trace(direct_gram), np.trace(winograd_gram))
    directions = {}
    for subspace, basis in (("all", HAAR), ("zero-sum", HAAR[1:])):
        eigenvalues, eigenvectors = np.linalg.eigh(basis @ delta @ basis.T)
        signs = np.sign(np.where(abs(eigenvalues) <= tolerance, 0, eigenvalues))
        if signs[0] < 0 < signs[-1]:
            order = "reverses"
        elif signs[0] < 0:
            order = "winograd-dominates"
        elif signs[-1] > 0:
            order = "im2col-dominates"
        else:
            order = "unresolved"
        witnesses = []
        for index in (0, -1):
            stencil = basis.T @ eigenvectors[:, index]
            # Apply the stencil to the paired arrays before subtraction, independently
            # of the Gram products and signed quadratic form.
            ref, d, w = (values @ stencil for values in (reference, direct, winograd))
            e_d, e_w = np.sum((d - ref)**2), np.sum((w - ref)**2)
            if abs(e_w - e_d - eigenvalues[index]) > max(tolerance * .01, 1e-28):
                raise ArithmeticError("Stencilled outputs disagree with the quadratic form")
            witnesses.append(dict(stencil=stencil.tolist(), sse=[float(e_d), float(e_w)],
                                  reference_energy=float(ref @ ref)))
        directions[subspace] = dict(order=order, eigenvalues=eigenvalues.tolist(), witnesses=witnesses)

    return dict(order=directions, sse_diag=tuple(np.trace(gram) for gram in grams),
                haar_delta=np.diag(in_basis).tolist(), grams=[gram.tolist() for gram in grams],
                robust={str(k): [bool(np.linalg.eigvalsh(k*k*gram-reference_gram)[-1] <= 0)
                                 for gram in (direct_gram, winograd_gram)] for k in DIVISORS})


def controls():
    # All patch positions are present once, preserving order at the first patch.
    a = np.arange(32).reshape(1, 2, 4, 4)
    np.testing.assert_array_equal(patches(a)[0], [0, 1, 4, 5])
    np.testing.assert_array_equal(np.sort(patches(a).ravel()), np.arange(32))
    reference = np.ones_like(a, dtype=float)
    direct = reference + .5
    winograd = reference + np.broadcast_to(np.array([1., -1., 1., -1.]), a.shape)
    record = compare_grams(reference, direct, winograd)
    assert record["order"]["all"]["order"] == "reverses"
    assert record["order"]["zero-sum"]["order"] == "im2col-dominates"
    assert record["sse_diag"][1] < record["sse_diag"][2]
    # Same norms and marginal energies can conceal distinct error directions.
    equal_marginals = compare_grams(reference, reference + 1, winograd)
    np.testing.assert_array_equal(np.diag(equal_marginals["grams"][1]),
                                  np.diag(equal_marginals["grams"][2]))
    assert equal_marginals["order"]["all"]["order"] == "reverses"
    # After separate normalization, a common radial error can vanish.
    a = np.stack((a[0] + 1., a[0] + 2.), axis=0)
    assert np.max(abs(rms_norm(a * 2) - rms_norm(a))) < 1e-8


def schedule_results():
    source = load()
    schedules = defaultdict(dict)
    for item in source["schedules"]:
        if (item["layout"], item["ports"], item["write_gap"]) == ("aligned", "split", 1):
            schedules[item["operator"]][item["mode"], item["prep_pitch"]] = item
    results = {}
    for number, items in schedules.items():
        results[number] = {}
        for pitch, cap, inverse in PROFILE:
            direct = variants(items[SCHEMES[0], 1], cap, inverse)
            winograd = variants(items[SCHEMES[1], pitch], cap, inverse)
            results[number][f"{pitch}/{cap}/{inverse}"] = compare(direct, winograd)
    assert len(results) == 45
    return results, {(item["operator"], item["region"]): item["modes"] for item in source["norm_quality"]}


def report():
    manifest = json.loads((ARCHIVE / "index.json").read_text())
    source = (ARCHIVE / CAPTURE / "report.json.gz").read_bytes()
    member, = [item for item in manifest["files"] if item["archive"] == f"{CAPTURE}/report.json.gz"]
    assert sha256(source).hexdigest() == member["archive_sha256"]
    model = json.loads(gzip.decompress(source))
    identities, provenance = norm_sources(model)
    schedules, reference_norm = schedule_results()
    rows = []
    for operator in model["operators"]:
        if not operator["layer"].endswith(".conv1.conv"):
            continue
        shape, reference, candidates = load_norm_operator(operator, identities)
        a, b = (np.asarray(candidates[mode], dtype=np.float64).reshape(shape) for mode in SCHEMES)
        for index, (ref, d, w) in enumerate(zip(np.asarray(reference).reshape(shape), a, b, strict=True)):
            pre = compare_grams(ref, d, w)
            post = compare_grams(*map(rms_norm, (ref, d, w)))
            number = operator["operator"]
            known = reference_norm[number, index]
            for mode, sse in zip(SCHEMES, post["sse_diag"][1:], strict=True):
                np.testing.assert_allclose(sse, known[mode]["sse"], rtol=2e-10, atol=1e-24)
                np.testing.assert_allclose(post["sse_diag"][0], known[mode]["reference_energy"], rtol=2e-10)
            rows.append(dict(operator=number, region=index, pre=pre, post=post))
    assert len(rows) == len(reference_norm) == 105
    results = {number: schedules[number] for number in sorted({row["operator"] for row in rows})}
    return dict(provenance=provenance, records=rows, schedules=results)


def summary(result):
    rows = result["records"]
    for cut in ("pre", "post"):
        for subspace in ("all", "zero-sum"):
            print(cut, subspace, dict(Counter(row[cut]["order"][subspace]["order"] for row in rows)))
        for k in DIVISORS:
            print(cut, k, dict(Counter(tuple(row[cut]["robust"][str(k)]) for row in rows)))
    for scenario in ("1/16384/local", "1/2097152/local", "4/2097152/local", "1/2097152/external"):
        print(scenario, sum(result["schedules"][row["operator"]][scenario]["status"] == "fits"
                            and row["post"]["order"]["zero-sum"]["order"] == "reverses" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controls()
    result = report()
    summary(result)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json.gz").write_bytes(
        gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    main()
