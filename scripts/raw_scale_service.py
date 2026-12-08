"""Dense finite FIFO/VPU witnesses; abstract service slots, never chip time."""

from collections import deque
import argparse
from pathlib import Path


from experiment_evidence import save_report, source_provenance

ROOT = Path(__file__).resolve().parents[1]


def simulate(m, columns, rate, capacity):
    if any(type(x) is not int or x < 1 for x in (m, columns, rate, capacity)):
        raise ValueError(
            "positive integer geometry, VPU rate and FIFO capacity required"
        )
    jobs = [
        (column, coordinate, row)
        for column in range(columns)
        for coordinate in range(4)
        for row in range(m)
    ]
    raw = [None] * m
    sigma = [None] * m
    queue = deque()
    cursor = ticks = stalls = high = retired = returns = muls = 0
    raw_reads = raw_writes = scale_reads = scale_writes = 0
    trace = []
    while cursor < len(jobs) or queue:
        assert ticks < 20 * len(jobs) + 10
        consumed = incoming = None
        if queue:
            item = queue[0]
            column, coordinate, row = item["job"]
            spent = min(rate, item["remaining"])
            item["remaining"] -= spent
            muls += spent
            if item["remaining"] == 0:
                # At most ONE completed packet per tick: spatial SRAM is 1R1W.
                consumed = item["job"]
                if coordinate == 2:
                    assert sigma[row] is None
                    sigma[row] = column
                    scale_writes += 1
                elif coordinate == 3:
                    assert sigma[row] == column
                    sigma[row] = None
                    scale_reads += 1
                queue.popleft()
                retired += 1
        if cursor < len(jobs):
            column, coordinate, row = jobs[cursor]
            if coordinate == 0 or len(queue) < capacity:
                incoming = jobs[cursor]
                if coordinate == 0:
                    assert raw[row] is None
                    raw[row] = (column, 0)
                    raw_writes += 1
                else:
                    if coordinate == 2:
                        assert raw[row] == (column, 0)
                        raw[row] = (column, 2)
                        raw_reads += 1
                        raw_writes += 1
                    elif coordinate == 3:
                        assert raw[row] == (column, 2)
                        raw[row] = None
                        raw_reads += 1
                    queue.append(
                        dict(job=incoming, remaining=1 if coordinate == 3 else 2)
                    )
                    returns += 1
                cursor += 1
            else:
                stalls += 1
        assert len(queue) <= capacity
        high = max(high, len(queue))
        if m == 4 and columns == 2:
            trace.append(
                dict(tick=ticks, input=incoming, retired=consumed, occupancy=len(queue))
            )
        ticks += 1
    assert cursor == 4 * m * columns and retired == returns == 3 * m * columns
    assert muls == 5 * m * columns
    assert all(value is None for value in raw + sigma)
    assert raw_reads == raw_writes == 2 * m * columns
    assert scale_reads == scale_writes == m * columns
    return dict(
        m=m,
        columns=columns,
        vector_multiply_capacity_per_tick=rate,
        fifo_slots=capacity,
        array_vectors=cursor,
        fixed_returns=returns,
        vector_multiplies=muls,
        abstract_ticks=ticks,
        array_backpressure_ticks=stalls,
        peak_fifo_slots=high,
        fifo_fixed_fp32_bytes=512 * capacity,
        raw_reads=raw_reads,
        raw_writes=raw_writes,
        scale_reads=scale_reads,
        scale_writes=scale_writes,
        trace=trace,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance = source_provenance(
        ROOT, (Path(__file__).name, "experiment_evidence.py")
    )
    runs = [
        simulate(m, c, r, q)
        for m in (4, 16, 64)
        for c in (2, 4, 16)
        for r in (1, 2, 4)
        for q in (1, 4, 16)
    ]
    out = args.output
    out.resolve().relative_to(ROOT / "results")
    out.mkdir(parents=True, exist_ok=False)
    save_report(
        out / "report.json",
        dict(
            status="complete",
            **provenance,
            runs=runs,
            limitations=[
                "Dense-only one-raw-plane completed-role bypass with one raw read/write, independent scale cache read/write, one fixed link transfer, and one consumer packet completion per abstract tick. Immediate read/modify/write forwarding and independent local integer add/sign units are explicit assumptions.",
                "FIFO retains fixed 128-FP32 packets and source phase tags; consume-before-enqueue gives one tick minimum packet latency. Scale formation/application occupy two abstract multiply slots for P2; isolated P1 also needs two; P3 one. At most one packet retires per tick to avoid inventing extra spatial SRAM ports.",
                "Strict FIFO and per-row raw/scale ownership checked; no next column scale overwrite before prior B retirement. No MAC fill, SRAM latency, quantizer, weight programming, physical bank mapping, sparse phases or implemented arithmetic pipelines. Service slots are not target clocks or an optimality proof.",
                "Same five vector multiplies per dense column as the matched baseline. A slow VPU limits both; absolute throughput here must not be presented as a speedup over the baseline.",
            ],
        ),
    )
    for row in runs:
        if row["m"] == 64 and row["columns"] == 16 and row["fifo_slots"] in (1, 16):
            print({k: v for k, v in row.items() if k != "trace"})


if __name__ == "__main__":
    main()
