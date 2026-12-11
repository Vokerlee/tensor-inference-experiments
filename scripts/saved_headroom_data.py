"""Hash-bound access to existing moment and receiver statistics, without models."""

from dataclasses import dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MOMENTS = ROOT / "reports/statistics/2026-12-10-conditional-moments"
RECEIVERS = ROOT / "reports/statistics/2026-12-10-receiver-witness"
MOMENT_FIELDS = {
    "group_variance", "group_maximum", "measured_bias", "bias_cap",
    "exact_mean", "group_mean", "fourth_upper", "exponents",
    "bias_output_squared", "reference_squared", "rne_error_squared",
}
RECEIVER_FIELDS = {
    "reference_squared", "source_delta_squared", "actual_error_squared",
    "gram", "source_pot_exponents", "weight_pot_exponents",
}


class Capsule:
    """Verify complete member identities before exposing arrays in memory."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.manifest = json.loads((directory / "manifest.json").read_text())
        archive = directory / "evidence.zip"
        if sha256(archive.read_bytes()).hexdigest() != self.manifest["capsule_sha256"]:
            raise ValueError(f"Capsule hash mismatch: {directory.name}")
        self.archive = zipfile.ZipFile(archive)
        try:
            if set(self.archive.namelist()) != set(self.manifest["members"]):
                raise ValueError("Capsule member set differs from its manifest")
            for name in self.manifest["members"]:
                self.read(name)
            result_directory = self.manifest.get("result_directory")
            self.prefix = result_directory + "/" if result_directory else ""
            self.report_bytes = self.read(self.prefix + "report.json")
            self.report = json.loads(self.report_bytes)
            if self.report["status"] != "complete" or len(self.report["cases"]) != 20:
                raise ValueError("The complete twenty-case report is required")
        except BaseException:
            self.archive.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.archive.close()

    def read(self, name: str) -> bytes:
        data = self.archive.read(name)
        if sha256(data).hexdigest() != self.manifest["members"][name]:
            raise ValueError(f"Member hash mismatch: {name}")
        return data

    def statistics_bytes(self, record: dict) -> bytes:
        """Return verified case bytes for either historical capsule layout."""
        data = self.read(self.prefix + record["statistics"])
        if sha256(data).hexdigest() != record["statistics_sha256"]:
            raise ValueError("Statistics do not match the recorded case")
        return data

    def arrays(self, record: dict, expected: set[str]) -> dict[str, np.ndarray]:
        data = self.statistics_bytes(record)
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            if set(archive.files) != expected:
                raise ValueError("Unexpected statistics field set")
            arrays = {name: archive[name].copy() for name in archive.files}
        for name, value in arrays.items():
            if value.dtype.kind not in "iuf" or not np.isfinite(value).all():
                raise ValueError(f"Nonfinite or nonnumeric statistics: {name}")
            if name not in {"exponents", "source_pot_exponents", "weight_pot_exponents"}:
                if name != "gram" and (value < 0).any():
                    raise ValueError(f"Negative squared/moment statistic: {name}")
        return arrays


@dataclass(frozen=True)
class SavedCase:
    index: int
    moment_record: dict
    receiver_record: dict
    moments: dict[str, np.ndarray]
    receiver: dict[str, np.ndarray]
    group_sizes: np.ndarray


def joined_cases(moments: Capsule, receivers: Capsule):
    """Join all original cases in order, preserving baseline and row identities."""
    if moments.report["reference_report_sha256"] != sha256(receivers.report_bytes).hexdigest():
        raise ValueError("Moment report refers to a different receiver report")
    if moments.report["bits"] != [4, 6, 8] or receivers.report["activation_bits"] != [4, 6, 8]:
        raise ValueError("The original three activation widths are required")
    total_rows = 0
    for index, (moment, receiver) in enumerate(zip(
        moments.report["cases"], receivers.report["cases"], strict=True
    )):
        ignored = {"curves", "statistics", "statistics_sha256"}
        for name in (moment.keys() & receiver.keys()) - ignored:
            if moment[name] != receiver[name]:
                raise ValueError(f"Case identity mismatch at {index}: {name}")
        rows, reduction, columns = moment["selected_matrix_shape"]
        if columns != 128 or reduction <= columns or rows < 1:
            raise ValueError("Expected original wide-input N128 receiver panels")
        if len(moment["selected_rows"]) != rows or len(set(moment["selected_rows"])) != rows:
            raise ValueError("Saved source-row identities must remain unique and complete")
        left = moments.arrays(moment, MOMENT_FIELDS)
        right = receivers.arrays(receiver, RECEIVER_FIELDS)
        groups = (reduction + 255) // 256
        for name in MOMENT_FIELDS - {"reference_squared", "bias_output_squared", "rne_error_squared"}:
            if left[name].shape != (3, rows, groups):
                raise ValueError(f"Moment shape mismatch: {name}")
        if left["reference_squared"].shape != (rows,) or right["gram"].shape != (128, 128):
            raise ValueError("Reference/Gram shape mismatch")
        if any(left[name].shape != (3, rows) for name in ("bias_output_squared", "rne_error_squared")):
            raise ValueError("Output-bias/error shape mismatch")
        for a, b in [("reference_squared", "reference_squared"),
                     ("rne_error_squared", "actual_error_squared"),
                     ("exponents", "source_pot_exponents")]:
            if not np.array_equal(left[a], right[b]):
                raise ValueError(f"Original saved arrays disagree: {a}/{b}")
        if right["source_delta_squared"].shape != (3, rows):
            raise ValueError("Residual-energy shape mismatch")
        total_rows += rows
        sizes = np.minimum(256, reduction - 256 * np.arange(groups))
        yield SavedCase(index, moment, receiver, left, right, sizes)
    if total_rows != 1888:
        raise ValueError("The original 1888 saved rows must all be retained")
