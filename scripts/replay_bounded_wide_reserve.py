"""Price pre-reserved space for late exact or wide records on two saved graphs."""

import argparse
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path

from compare_feedback_slot_addressing import (
    ARCHIVE, GEOMETRY, LINE, QUOTA, RATES, SECTOR, SANA, AddressProjection,
    PhysicalTags, Shape, actor, phased_tail, realize_fit, sana_fit,
)
from gradient_line_ownership import schedule
from gradient_streamed_landing import ARENA, RAW_BYTES, ROOT, ROWS, align, exact_source, independent_source, prepare
from sana_feedback_resource_sensitivity import FEEDBACK


GRADIENT = ROOT / "reports/statistics/2026-12-20-gradient-line-ownership/result.json.gz"
GROUP = 128
CUTOFF = 900_000


def assembly_sizes(lengths, window):
    offset = 0
    start, count = window["start"], window["count"]
    for i, size in enumerate(lengths):
        record = RAW_BYTES if start <= i < start + count else size
        yield offset % LINE + record + 2
        offset += record + 2


def gradient_frame(lengths, start, count):
    peak = max(assembly_sizes(lengths, dict(start=start, count=count)))
    offset = sum(lengths) + 2 * len(lengths) + sum(RAW_BYTES - n for n in lengths[start:start+count])
    capacity = align(offset, LINE) + 2 * RAW_BYTES + 2 * LINE
    return dict(start=start, count=count, payload=offset, assembly=peak, capacity=capacity,
                fits=capacity <= ARENA and peak <= 2 * LINE,
                fits_with_carry=capacity <= ARENA and peak <= 2 * LINE + 1)


def gradient_case(source, archived):
    reference = archived["reference"]
    prepared = prepare(source, line_bytes=LINE, across_panels=True)
    order = sorted(prepared[2])
    lengths = [prepared[2][key] for key in order]
    base = schedule(source, prepared, LINE, ROWS, "K-major", 2, 1, reference, stream=True)
    assert base == archived["widths"][-1]["sequential"]
    floors = []
    time_samples = []
    for length in range(13):
        positions = [gradient_frame(lengths, start, length)
                     for start in range(len(order) + 1 - length)]
        best = min(positions, key=lambda row: (row["capacity"], row["assembly"]))
        worst = max(positions, key=lambda row: (row["capacity"], row["assembly"]))
        over_assembly = sum(row["assembly"] > 2 * LINE for row in positions)
        floors.append(dict(length=length, total=len(positions),
                           accepted=sum(row["fits"] for row in positions),
                           accepted_with_carry=sum(row["fits_with_carry"] for row in positions),
                           over_assembly=over_assembly, best=best, worst=worst))
        for name, row in (("earliest", positions[0]), ("latest", positions[-1]),
                          ("feasible_largest", max((p for p in positions if p["fits"]),
                                                  key=lambda p: p["payload"], default=None)),
                          ("carry_only", next((p for p in positions
                                              if p["fits_with_carry"] and not p["fits"]), None))):
            if row is None or not row["fits_with_carry"]:
                continue
            start = row["start"]
            raw = set(order[start:start + length])
            candidate = schedule(
                source, prepare(source, line_bytes=LINE, across_panels=True, raw_packets=raw),
                LINE, ROWS, "K-major", 2, 1, reference, stream=True, carry_byte=not row["fits"],
            )
            assert candidate["fits_reused_assembly"]
            assert candidate["inventory"]["live_assembly"] == row["assembly"]
            assert candidate["reused_assembly_peak"] == row["capacity"]
            carry_ticks = sum(amount == 2 * LINE + 1 for amount in assembly_sizes(lengths, row))
            assert (carry_ticks > 0) == (not row["fits"])
            time_samples.append(dict(label=name, **row, finish=candidate["finish"], carry_ticks=carry_ticks))
    return dict(reference=reference["finish"], backing=archived["raw_backing"]["finish"],
                floors=floors, time_samples=time_samples)


def gradient_cases():
    blob = GRADIENT.read_bytes()
    archived = json.loads(gzip.decompress(blob))
    offsets = [row["offset"] for row in archived["cases"] if isinstance(row["offset"], int)]
    sources, capture = exact_source(offsets)
    independent, derivation = independent_source()
    cases = []
    for source, row in zip([*sources, independent], archived["cases"], strict=True):
        case = gradient_case(source, row)
        cases.append(dict(offset=row["offset"], **case))
    return dict(sha256=sha256(blob).hexdigest(), capture=capture, independent=derivation,
                cases=cases)


def online_addresses(bits, quota):
    """Assign each arriving wide record from the front and narrow from the back."""
    lines = (len(bits) + quota + 1) // 2
    front = 0
    back = 2 * lines
    addresses = []
    count = 0
    for wide in bits:
        if wide:
            count += 1
            if count > quota or front + 2 > back:
                return None
            addresses.append((front, front + 1))
            front += 2
        else:
            if front == back:
                return None
            back -= 1
            addresses.append((back,))
    assert sum(map(len, addresses)) == len(bits) + count
    assert len({slot for record in addresses for slot in record}) == len(bits) + count
    assert len({slot // 2 for record in addresses for slot in record}) == (len(bits) + count + 1) // 2
    return addresses


class ReservedCalendar(PhysicalTags):
    """Worst parity service in each slot, plus two ticks for streaming counters."""

    def __init__(self, quota, groups):
        self.counter_ticks = 2
        self.parity_ticks = int(quota > 0 and quota % 2 == 0)
        count = quota * groups
        physical = (GROUP + quota + 1) // 2 * LINE
        size = (GROUP + quota) * SECTOR
        operations = {(phase, i * GROUP): (size, physical, physical, 0)
                      for phase in range(3) for i in range(groups)}
        super().__init__(count, "group_lines", "spread", operations)

    def add(self, resource, amount, kind, *dependencies, ticks=None):
        if kind in FEEDBACK:
            counter = super().add("result", 0, "ownership_counter_setup", *dependencies,
                                  ticks=self.counter_ticks + self.parity_ticks)
            dependencies = (counter,)
        return super().add(resource, amount, kind, *dependencies, ticks=ticks)


def verify_window_quota(quota):
    for count in range(quota + 1):
        for bits in (
            [1] * count + [0] * (GROUP - count),
            [0] * (GROUP - count) + [1] * count,
            [int((i + 1)*count//GROUP > i*count//GROUP) for i in range(GROUP)],
        ):
            assert online_addresses(bits, quota) is not None
    if quota < GROUP:
        assert online_addresses([1] * (quota + 1) + [0] * (GROUP - quota - 1), quota) is None


def sana_cases():
    cohort, resource, landmark = [json.loads(p.read_bytes()) for p in (ARCHIVE, GEOMETRY, SANA)]
    shape = Shape(**resource["shape"])
    raw = actor(next(x["plan"] for x in cohort["cases"] if x["label"] == "paid_512"))
    contexts = raw.rows * shape.panels
    assert contexts % GROUP == 0
    groups = contexts // GROUP
    reserved = cohort["capacity"] - QUOTA * shape.panels * SECTOR
    tail = phased_tail(shape, cohort["receivers"],
                       dict(zip(("dma_B_per_tick", "result_B_per_tick", "rhs_B_per_tick"), RATES)))
    exact = next(row["exact"] for row in landmark["first_tile_deadlines"] if row["deadline"] == CUTOFF)
    profile = []
    for limit in (0, 1, 4, 8, 16, 24, 32, 38, 39, 40, 41):
        verify_window_quota(limit)
        plan = sana_fit(shape, raw, 0, "group_lines")[0]
        used = plan.result_bytes + groups * ((limit + 1) // 2) * LINE + LINE
        plan = sana_fit(shape, raw, limit * groups, "group_lines")[0]
        if used > reserved:
            profile.append(dict(limit=limit, fixed_bytes=used, fits=False))
            continue
        fit = replace(plan, result_bytes=used), None, 0
        # The wide count is padded to the reservation, and read/write orders
        # are held fixed. Running the padded schedule also bounds the port
        # work of a smaller count within each owner group.
        cal = ReservedCalendar(limit, groups)
        recycle = used < reserved - shape.panels * SECTOR
        actual = realize_fit(shape, fit, "paid_512", True, QUOTA, True, True, tail,
                             cal, AddressProjection, recycle=recycle)
        feasible = [row for row in actual["schedules"] if row["first_qkv_tile"] <= CUTOFF]
        best = min(feasible, key=lambda row: row["qk_export"], default=None)
        profile.append(dict(limit=limit, fixed_bytes=used, fits=True, plan=actual, best=best,
                            beats_exact=best is not None and best["qk_export"] < exact["qk_export"]))
    return dict(contexts=contexts, groups=groups, cutoff=CUTOFF, exact=exact, cases=profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = dict(gradient=gradient_cases(), sana=sana_cases())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for row in result["gradient"]["cases"]:
        print(row["offset"], [(r["length"], r["accepted"], r["accepted_with_carry"], r["over_assembly"]) for r in row["floors"]])
    for row in result["sana"]["cases"]:
        print(row["limit"], row["fixed_bytes"], row.get("beats_exact"),
              None if not row.get("best") else
              (row["best"]["first_qkv_tile"], row["best"]["qk_export"]))


if __name__ == "__main__":
    main()
