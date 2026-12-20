"""Audit a raw input handoff before the lossless ConvNeXt append."""

import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path

from check_result_release_contract import Traced, TraceFactory
from gradient_line_ownership import CONTRACT
from gradient_streamed_landing import ARENA, RAW_BYTES, ROOT, exact_source, independent_source, make_calendar, prepare


PRIOR = ROOT / "reports/statistics/2026-12-20-gradient-line-ownership/result.json.gz"


def compare(source, case):
    fixed = next(group for group in case["widths"] if group["width"] == 512)
    reference = fixed["best_shared"]
    prepared = prepare(source, line_bytes=512, across_panels=True)
    results = []
    for slots in (1, 2):
        for early_reuse in (None, "whole", "halves"):
            factory = TraceFactory(Traced)
            row = make_calendar(source, prepared, "K-major", 4, True, slots, "slab",
                                line_bytes=512, ordered_lines=True, control_ticks=1, directory=False,
                                carry_byte=True, calendar_type=factory, early_reuse=early_reuse)
            assert all(row["bytes"][name] == reference["bytes"][name] for name in (*CONTRACT, "slab_append", "slab_read"))
            if not early_reuse and slots == 2:
                assert row["completions_sha256"] == reference["completions_sha256"]
            peak = row["settled"] + max(slots * RAW_BYTES + 2 * RAW_BYTES, 4 * RAW_BYTES)
            assert peak <= ARENA
            if early_reuse:
                cal = factory.cal
                starts, ends = cal.traces[row["policy"]]
                names = ("raw_land_first", "raw_land_second", "copy_first", "copy_second", "encoder_stage_read")
                indices = {name: [i for i, task in enumerate(cal.tasks) if task[2] == name] for name in names}
                count = len(indices["raw_land_first"])
                assert all(len(ids) == count for ids in indices.values())
                assert sum(row["bytes"][name] for name in names[:2]) == count * RAW_BYTES
                assert sum(row["bytes"][name] for name in names[2:]) == 2 * count * RAW_BYTES
                for packet in range(slots, count):
                    for land, copied in zip(names[:2], names[2:4], strict=True):
                        assert ends[indices[copied][packet-slots]] <= starts[indices[land][packet]]
                if early_reuse == "whole":
                    assert all(ends[indices["copy_second"][i-slots]] <= starts[indices["raw_land_first"][i]]
                               for i in range(slots, count))
                else:
                    row["first_halves_ahead_of_old_second"] = sum(
                        starts[indices["raw_land_first"][i]] < ends[indices["copy_second"][i-slots]]
                        for i in range(slots, count))
            results.append(dict(reserved_local=peak, **row))
    print(case["offset"], [(r["slots"], r.get("early_reuse"), r["finish"],
                            r.get("first_halves_ahead_of_old_second")) for r in results], flush=True)
    return dict(label=case["offset"], backing=case["raw_backing"], rows=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prior = gzip.decompress(PRIOR.read_bytes())
    data = json.loads(prior)
    primary = data["cases"][0]
    source, _ = exact_source([primary["offset"]])
    independent, _ = independent_source()
    cases = [compare(source[0], primary), compare(independent, data["cases"][-1])]
    args.output.write_text(json.dumps(dict(parent=sha256(prior).hexdigest(), cases=cases),
                                      separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
