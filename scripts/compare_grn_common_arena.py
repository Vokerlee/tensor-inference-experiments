"""Replay static and guarded common-arena placements for GRN/FC2."""

from copy import copy
from itertools import product
import json

from audit_grn_retention_service import HEAD_BYTES, RETURN, TAIL_BYTES, WIDE_PAIR, Service, choices


PROFILES = ((8, 8, 128, 2), (1, 8, 32, 8))
CAPACITIES = (40 * 1024, 48 * 1024)
MENUS = (("raw", "reuse"), ("project-prefix", "reuse"),
         ("project-prefix", "reserved-copy"), ("project-group", "reuse"))
SCRATCH = WIDE_PAIR + HEAD_BYTES + TAIL_BYTES + 2 * RETURN


class ArenaReplay(Service):
    """Reuse the service policy and measure or enforce its placement."""

    def __init__(self, *args, arena, guarded, **kwargs):
        super().__init__(*args, **kwargs)
        self.arena = arena
        self.guarded = guarded
        self.arena_peak = 0

    def live_bytes(self, tick):
        final_in_flight = self.matrix is not None and self.matrix[1].startswith("final-")
        # A previous returned vector can coexist with the reserved future
        # destination. The existing model does not permit double retirement.
        pending_output = RETURN if final_in_flight else 0
        return (self.used + max(self.copy_bytes(), self.reserved_copy(tick))
                + self.pair_bytes + self.normalize_bytes + self.output_bytes + pending_output)

    def apply(self, operation, tick):
        self.arena_peak = max(self.arena_peak, self.live_bytes(tick))
        state = {key: copy(value) for key, value in vars(self).items()
                 if key != "packets"} if self.guarded else None
        operation(tick)
        live = self.live_bytes(tick)
        if state is not None and live > self.arena:
            self.__dict__.update(state)
            self.stats["arena_admission_blocks"] += 1
        else:
            self.arena_peak = max(self.arena_peak, live)

    def ingress(self, tick):
        self.apply(super().ingress, tick)

    def start(self, tick):
        self.apply(super().start, tick)

    def run(self):
        result = super().run()
        if self.guarded:
            assert self.arena_peak <= self.arena
        assert self.arena_peak >= result["peak_live"]
        return dict(result, arena_peak=self.arena_peak)


def replay_menu(packets, capacity, profile):
    for (route, replace), strategy in product(MENUS, ("static-calendar", "static-reserve", "guarded")):
        core = capacity - SCRATCH if strategy == "static-reserve" else capacity
        replay = ArenaReplay(packets[route], route, core, *profile, replace, arena=capacity,
                            guarded=(strategy == "guarded"))
        result = replay.run()
        yield dict(strategy=strategy, route=route, replace=replace,
                   feasible=result["finish"] is not None and result["arena_peak"] <= capacity,
                   **result)


def select(records):
    candidates = [row for row in records if row["feasible"]]
    return min(candidates, key=lambda row: (row["finish"], row["arena_peak"])) if candidates else None


def main():
    blocks, numerical = {}, {}
    for block in range(3):
        packets, hashes, _ = choices(block)
        numerical[block] = dict(hashes=hashes, rows=len(packets["raw"]))
        for capacity, profile in product(CAPACITIES, PROFILES):
            blocks[block, capacity, profile] = list(replay_menu(packets, capacity, profile))
        print(f"Replayed sampled source block {block}", flush=True)

    def static(rows):
        return [row for row in rows if row["strategy"].startswith("static-")]

    def policy(row):
        return (row["strategy"], row["route"], row["replace"]) if row else None

    summary = []
    for (block, capacity, profile), rows in blocks.items():
        training = blocks[0, capacity, profile]
        early_static = policy(select(static(training)))
        transfer = next((row for row in rows if policy(row) == early_static), None)
        summary.append(dict(
            block=block, capacity=capacity, profile=profile, transferred=transfer,
            raw=select([row for row in rows if row["route"] == "raw"]),
            best_static=select(static(rows)), best_guarded=select([
                row for row in rows if row["strategy"] == "guarded"
            ]), records=rows,
        ))
    assert any(row["finish"] is not None and not row["feasible"]
               for case in summary for row in case["records"] if row["strategy"] == "static-calendar")
    assert all(case["raw"] is None for case in summary if case["capacity"] == CAPACITIES[0])
    print(json.dumps(dict(metadata=numerical, scratch=SCRATCH, cases=summary), indent=2))


if __name__ == "__main__":
    main()
