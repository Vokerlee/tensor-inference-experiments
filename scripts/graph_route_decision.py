"""Choose from verified finite plans with named reservations and outputs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Contract:
    capacities: dict
    deadlines: dict
    quality_deadline: int


@dataclass(frozen=True)
class Witness:
    identity: tuple
    peak: dict
    outputs: dict
    quality_tick: int | None
    bytes: int

    def resource_eligible(self, contract):
        return (
            self.peak.keys() == contract.capacities.keys()
            and self.quality_tick is not None
            and self.quality_tick <= contract.quality_deadline
            and all(self.peak[region] <= limit for region, limit in contract.capacities.items())
        )


def select(incumbent, candidates, contract):
    """Retain a feasible incumbent unless an admissible witness strictly improves final time."""
    def eligible(witness):
        return witness.resource_eligible(contract) and all(
            witness.outputs[name] <= limit for name, limit in contract.deadlines.items()
        )

    if not eligible(incumbent):
        raise ValueError("the incumbent must satisfy the supplied contract")
    alternatives = [w for w in candidates if eligible(w) and w.outputs["final"] < incumbent.outputs["final"]]
    return min(alternatives, key=lambda w: (w.outputs["final"], w.identity), default=incumbent)
