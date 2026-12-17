"""Evaluate the native LTX conv1 to RMSNorm cut on archived finite outputs."""

from hashlib import sha256
import json
from math import fsum, isclose, sqrt
from pathlib import Path
from zipfile import ZipFile

from ltx_lowering_receiver_comparison import ARCHIVE, CAPTURE, SCHEMES, load_array


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (ROOT / "reports/statistics/2026-12-02-ltx-complete-request-work"
          / "ltx-full-request-shapes-20261202/configuration/vae/config.json")
IMPLEMENTATION = (ROOT / "reports/statistics/2026-12-02-ltx-full-encoded-decoder"
                  / "ltx-encoded-full128-20261202/installed_autoencoder_kl_ltx.py")
EPSILON = 1e-8


def energy(values):
    return fsum(value * value for value in values)


def normal(vector):
    magnitude = sqrt(energy(vector))
    denominator = sqrt(magnitude**2 / len(vector) + EPSILON)
    result = [value / denominator for value in vector]
    return result, magnitude, magnitude / denominator


def compare(reference, candidate):
    want, magnitude, target_length = normal(reference)
    got, approximate, output_length = normal(candidate)
    reference_energy = energy(want)
    error = energy(a - b for a, b in zip(want, got, strict=True))
    radial = (output_length - target_length)**2
    angular = 0.0
    if magnitude and approximate:
        distance = energy(a / magnitude - b / approximate
                          for a, b in zip(reference, candidate, strict=True))
        angular = target_length * output_length * distance
    assert isclose(error, radial + angular, rel_tol=5e-10, abs_tol=1e-24)
    return reference_energy, error, radial, angular


def norm_sources(report):
    config = CONFIG.read_bytes()
    config_hash = sha256(config).hexdigest()
    assert config_hash == report["checkpoint"]["config_sha256"]
    config = json.loads(config)
    assert not any(config["decoder_inject_noise"]) and config["timestep_conditioning"]
    implementation = IMPLEMENTATION.read_bytes()
    implementation_hash = sha256(implementation).hexdigest()
    assert implementation_hash == "190108cb99ae5d49ddc18447e2394215441a9db8225021cb35a12755c2f6f3a8"
    manifest = json.loads((ARCHIVE / "evidence.json").read_bytes())
    identities = {item["archive"]: item["sha256"] for item in manifest["files"]}
    return identities, dict(config=config_hash, implementation=implementation_hash)


def load_norm_operator(operator, identities):
    number = operator["operator"]
    relative = f"{CAPTURE}/operator{number:03d}-outputs.npz"
    path = ARCHIVE / relative
    assert identities[relative] == operator["arrays_sha256"] == sha256(path.read_bytes()).hexdigest()
    with ZipFile(path) as archive:
        shape, reference = load_array(archive, "reference_fp64", "<f8")
        candidates = {mode: load_array(archive, mode + "__output", "<f4") for mode in SCHEMES}
    assert shape[2:] == (2, 4, 4) and shape[:2] == (operator["samples"], operator["outputs"])
    assert all(candidate_shape == shape for candidate_shape, _ in candidates.values())
    return shape, reference, {mode: values for mode, (_, values) in candidates.items()}


def norm_regions(report):
    identities, provenance = norm_sources(report)
    controls()
    records = {}
    for operator in report["operators"]:
        if not operator["layer"].endswith(".conv1.conv"):
            continue
        number = operator["operator"]
        shape, reference, arrays = load_norm_operator(operator, identities)
        regions, channels = shape[:2]
        count = 32
        width = channels * count
        for region in range(regions):
            start = region * width
            per_mode = {}
            for mode, values in arrays.items():
                moments = [compare(reference[start + pos:start + width:count],
                                   values[start + pos:start + width:count]) for pos in range(count)]
                norm, sse, radial, angular = map(fsum, zip(*moments, strict=True))
                per_mode[mode] = dict(reference_energy=norm, sse=sse, radial=radial, angular=angular)
            assert per_mode[SCHEMES[0]]["reference_energy"] == per_mode[SCHEMES[1]]["reference_energy"]
            records[number, region] = per_mode
    assert len(records) == 105 and len({key[0] for key in records}) == 20
    return records, provenance


def controls():
    _, error, radial, angular = compare((3, -4), (6, -8))
    assert error < 1e-16 and radial < 1e-16 and angular == 0
    _, error, radial, angular = compare((3, -4), (4, 3))
    assert radial == 0 and isclose(angular, error)
    _, error, radial, angular = compare((3, -4), (0, 0))
    assert angular == 0 and isclose(radial, error)
