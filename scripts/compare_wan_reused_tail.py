"""Audit whether cost-free tail result forwarding makes the Wan gate timely."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from wan_uniform_service import PACKETS, VECTOR_TICKS, finish, fragments, issue_ready


REPORT = Path(__file__).resolve().parents[1] / "reports" / "statistics" / "2026-12-18-wan-partial-receiver"
RANK = 128
BUDGET = "16"


def load():
    src = REPORT / "evidence.zip"
    payload = src.read_bytes()
    manifest = json.loads((REPORT / "index.json").read_text())
    assert any(row["sha256"] == sha256(payload).hexdigest()
               for row in manifest["files"] if row["archive"] == src.name)
    with ZipFile(src) as z:
        return json.loads(gzip.decompress(z.read("report.json.gz")))


def serial_pair(left, right, start):
    """Minimum drain time over all interleavings of two frozen issue streams."""
    end = {(0, 0): start}
    for i in range(len(left) + 1):
        for j in range(len(right) + 1):
            if (i, j) == (0, 0):
                continue
            candidates = []
            if i:
                candidates.append(max(left[i - 1], end[i - 1, j]) + 1)
            if j:
                candidates.append(max(right[j - 1], end[i, j - 1]) + 1)
            end[i, j] = min(candidates)
    return end[len(left), len(right)]


def calendar(prefix, route, layout, archived):
    wide_prefix, *_ = fragments(layout, 0, prefix)
    wide, *narrow = fragments(layout, prefix, PACKETS)
    narrow = narrow[("direct", "winograd").index(route)]
    start = finish(wide_prefix, 0) - VECTOR_TICKS
    fixed_original = finish(issue_ready(layout)[0], 0)
    fixed_matched = finish(wide, start)
    low_preselected = finish(narrow, start)
    serial = serial_pair(wide, narrow, start) + VECTOR_TICKS
    parallel = max(fixed_matched, low_preselected)
    assert archived["prefix"] == start and archived["deadline"] == fixed_original
    assert parallel >= min(fixed_original, fixed_matched)
    return dict(layout=layout, prefix=prefix, route=route, original_wide=fixed_original,
                matched_wide=fixed_matched, best_fixed_wide=min(fixed_original, fixed_matched),
                narrow_if_known=low_preselected, reused_serial=serial,
                reused_ideal_parallel=parallel, tail_wide_issues=len(wide),
                tail_narrow_issues=len(narrow), fallback_source_bytes=4 * (PACKETS - prefix) * 512)


def counts(records, prefix, route):
    rows = [path for r in records for path in r["paths"] if path["prefix"] == prefix and path["route"] == route]
    assert rows
    admitted = {
        str(rank): sum(entry["causal"]["admitted"][BUDGET] is True for row in rows
                       for entry in row["attempts"] if entry["rank"] == rank)
        for rank in sorted({a["rank"] for row in rows for a in row["attempts"]})
    }
    exact = sum(row["actual"][BUDGET] is True for row in rows)
    assert all(n == 0 for rank, n in admitted.items() if int(rank) < RANK)
    return dict(rows=len(rows), exact=exact, admitted=admitted)


def main():
    data = load()
    schedules = [row for row in data["schedules"] if row["rank"] == 0]
    results = []
    for row in schedules:
        prefix, route = row["prefix"], row["route"]
        native = counts([r for r in data["records"] if r["kind"] == "captured"], prefix, route)
        witness = counts([r for r in data["records"] if r["kind"] != "captured"], prefix, route)
        assert native["rows"] == 12 and witness["rows"] == 2
        for layout, profile in row["profiles"].items():
            service = calendar(prefix, route, layout, profile)
            best = service["best_fixed_wide"]
            oracle_gain = max(0, best - service["narrow_if_known"]) * native["exact"]
            assert service["reused_serial"] >= service["reused_ideal_parallel"] >= best
            results.append(dict(**service, native=native, constructed=witness,
                                early_oracle_saved_ticks=oracle_gain,
                                fixed_narrow_legal_on_native=native["exact"] == native["rows"]))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
