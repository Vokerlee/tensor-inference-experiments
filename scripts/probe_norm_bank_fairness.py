"""Complete postprocessing of the existing receiving-prefix capsule only."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import platform
import zipfile

import numpy as np

from array_evidence_audit import array_identity
from experiment_evidence import save_report, source_provenance
from norm_bank_fairness import comparisons, evaluate_bank, prepare_bank


ROOT = Path(__file__).resolve().parents[1]
INPUT = Path("reports/statistics/2026-12-12-receiving-prefix-envelope/evidence.zip")
INPUT_SHA = "d9030a445c22239ae5a5a59845c455d5ef4597b129d6965bab82235fae4683d2"
SOURCES = ("norm_bank_fairness.py", "probe_norm_bank_fairness.py", "audit_norm_bank_fairness.py",
           "norm_summary_native.py", "prefix_pilot_arrays.py", "experiment_evidence.py",
           "array_evidence_audit.py", "audit_receiving_prefix_envelope.py")


def load_input():
    data = (ROOT / INPUT).read_bytes()
    if len(data) != 4239616 or sha256(data).hexdigest() != INPUT_SHA:
        raise ValueError("frozen input capsule changed")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if set(archive.namelist()) != {"report.json", "arrays.npz", "audit.json", "summary.json"}:
            raise ValueError("unexpected input capsule members")
        original = json.loads(archive.read("report.json"))
        audit = json.loads(archive.read("audit.json"))
        values = archive.read("arrays.npz")
    if original["status"] != "complete" or audit["per_row_bounds"] != 393216 or audit["status"] != "complete":
        raise ValueError("incomplete original experiment")
    if sha256(values).hexdigest() != original["arrays_sha256"]:
        raise ValueError("original array container changed")
    with np.load(io.BytesIO(values), allow_pickle=False) as arrays:
        needed = {name: arrays[name] for name in ("phi", "three_norm", "step", "left", "source_statistics")}
    for name, value in needed.items():
        shape = (2, 4, 32, 32, 3, 3) if name == "source_statistics" else (2, 2, 4, 32, 32, 3, 8)
        if value.shape != shape or value.dtype != np.dtype("<u4"):
            raise ValueError("original array layout changed")
    return original, needed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    directory = parser.parse_args().output
    directory.resolve().relative_to(ROOT / "results")
    directory.mkdir(parents=True, exist_ok=False)
    report = dict(schema=1, status="running", provenance=source_provenance(ROOT, SOURCES),
                  python=platform.python_version(), numpy=np.__version__,
                  input=dict(path=str(INPUT), bytes=4239616, sha256=INPUT_SHA),
                  profiles=[], chunks=[], groups=[], arrays={},
                  notes=dict(new_models=False, weights=False, receiving_products=False,
                             source_information="A/S for R2,T2,G2,prefix; A/S/C for T3,G3",
                             arrays="derived full arrays have exact regeneration inputs and whole-value hashes; no duplicate NPZ"))
    save_report(directory / "report.json", report)
    original, old = load_input()
    full = {name: np.zeros_like(old["phi"]) for name in ("R2", "T2", "G2", "G3")}
    for profile in original["profiles"]:
        context, part, tile = (profile[key] for key in ("context", "part", "tile"))
        bank = prepare_bank(profile["norm_words"])
        report["profiles"].append(dict(context=context, Kpart=part, Ntile=tile, **bank))
        for bit_index, bits in enumerate((4, 8)):
            coefficients = old["source_statistics"][bit_index, ..., part, :].reshape(-1, 3)
            methods = evaluate_bank(coefficients, profile["norm_words"], bank)
            phi = old["phi"][context, bit_index, ..., part, tile].ravel()
            prefix = np.minimum(old["step"][context, bit_index, ..., part, tile],
                                old["left"][context, bit_index, ..., part, tile]).ravel()
            if not (np.all(phi <= methods["T2"]) and np.all(methods["T2"] <= methods["G2"])
                    and np.all(methods["G2"] <= methods["R2"]) and np.all(methods["T3"] <= methods["G3"])
                    and np.array_equal(methods["T3"], old["three_norm"][context, bit_index, ..., part, tile].ravel())):
                raise ValueError("native norm ordering or archived T3 contract failed")
            for name in full:
                full[name][context, bit_index, ..., part, tile] = methods[name].reshape(4, 32, 32)
            report["chunks"].append(dict(context=context, bits=bits, Kpart=part, Ntile=tile,
                identities={name: array_identity(words) for name, words in methods.items()},
                phi=array_identity(phi), prefix=array_identity(prefix)))
        save_report(directory / "report.json", report)
    for context in range(2):
        for bit_index, bits in enumerate((4, 8)):
            for part in range(3):
                methods = {name: values[context, bit_index, ..., part, :] for name, values in full.items()}
                methods["T3"] = old["three_norm"][context, bit_index, ..., part, :]
                methods["prefix"] = np.minimum(old["step"][context, bit_index, ..., part, :],
                                                old["left"][context, bit_index, ..., part, :])
                report["groups"].append(dict(context=context, bits=bits, Kpart=part,
                                              cases=32768, **comparisons(methods)))
    report["arrays"] = {name: array_identity(words) for name, words in full.items()}
    report["status"] = "complete"
    report["case_count"] = 393216
    save_report(directory / "report.json", report)
    print(dict(status="complete", case_count=393216, profiles=len(report["profiles"]),
               chunks=len(report["chunks"]), derived_arrays=len(report["arrays"])), flush=True)


if __name__ == "__main__":
    main()
