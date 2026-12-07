"""Append completed-layer evidence without rewriting a growing full report.

A journal binds the exact case-start report. Retire it only after the caller
writes a complete case checkpoint. This is process-interruption recovery, not
an fsync/power-loss guarantee or automatic experiment resumption.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _line(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode()


class LayerJournal:
    def __init__(self, path: Path, report: Path, *, mode: str, layers: list[str]):
        if not mode or not layers or len(set(layers)) != len(layers):
            raise ValueError("a named mode and unique ordered layers required")
        self.path, self.report = path, report
        self.header = dict(
            schema=1, mode=mode, report_sha256=_digest(report), layers=list(layers)
        )
        self.records = 0
        payload = _line(self.header)
        with path.open("xb") as stream:
            stream.write(payload)
        self.bytes_written = len(payload)

    def append(self, layer: dict[str, Any]) -> None:
        expected = self.header["layers"]
        if (
            self.records >= len(expected)
            or layer.get("layer") != expected[self.records]
        ):
            raise ValueError("completed layers must follow the declared order")
        payload = _line(layer)
        with self.path.open("ab") as stream:
            stream.write(payload)
        self.records += 1
        self.bytes_written += len(payload)

    @property
    def statistics(self) -> dict[str, int]:
        return dict(
            completed_layer_records=self.records,
            logical_journal_bytes=self.bytes_written,
        )

    def retire(self) -> None:
        if self.records != len(self.header["layers"]):
            raise ValueError("retain partial layer evidence until the case completes")
        if _digest(self.report) == self.header["report_sha256"]:
            raise ValueError("write a new complete-case checkpoint before retiring")
        self.path.unlink()


@dataclass(frozen=True)
class RecoveredLayers:
    mode: str
    layers: tuple[dict[str, Any], ...]
    incomplete_tail_bytes: int


def recover(path: Path, report: Path) -> RecoveredLayers:
    """Read an interrupted journal; retain only newline-committed records.

    An incomplete trailing record is reported, not silently treated as a layer.
    The original bytes remain untouched. Recovered layers are not completed
    network outputs, compact row arrays or a scientifically accepted result.
    """
    with path.open("rb") as stream:
        first = stream.readline()
        if not first.endswith(b"\n"):
            raise ValueError("a complete journal header required")
        header = json.loads(first)
        if header.get("schema") != 1 or header.get("report_sha256") != _digest(report):
            raise ValueError("journal must bind the unchanged case-start report")
        names = header.get("layers")
        if not names or len(set(names)) != len(names) or not header.get("mode"):
            raise ValueError("a declared mode and unique layer order required")
        layers = []
        incomplete = 0
        for line in stream:
            if not line.endswith(b"\n"):
                incomplete = len(line)
                break
            layer = json.loads(line)
            if len(layers) >= len(names) or layer.get("layer") != names[len(layers)]:
                raise ValueError("journal layer order differs from its declaration")
            layers.append(layer)
    return RecoveredLayers(header["mode"], tuple(layers), incomplete)
