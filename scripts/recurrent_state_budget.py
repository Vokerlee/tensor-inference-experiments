"""Exact small-state gate for a stochastic writeback-budget controller.

This is a finite rational experiment, not a neural-network kernel or an NPU
model. Transitions are diagonal contractions; inputs and read queries are fixed
before rounding. Each state has one value column. Both pre-write and post-write
readouts are reported, without equating their different error bounds.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product


@dataclass(frozen=True)
class Step:
    diagonal: tuple[F, ...]
    update: tuple[F, ...]
    query: tuple[F, ...]
    rho: F

    def __post_init__(self):
        if (not self.diagonal or len(self.update) != len(self.diagonal)
                or len(self.query) != len(self.diagonal)
                or not 0 <= self.rho <= 1
                or max(map(abs, self.diagonal)) > self.rho):
            raise ValueError("a dimension-matched diagonal contraction is required")

    def apply(self, state):
        return tuple(
            a * x + u
            for a, x, u in zip(self.diagonal, state, self.update, strict=True)
        )

    @property
    def query_norm_squared(self):
        return sum((q * q for q in self.query), F(0))


def backward_ceilings(steps, tolerances):
    """Largest scalar ceilings with zero future noise; None means infinity.

    These protect post-write reads. Pre-write reads also meet the same output
    tolerance because their inherited ledger does not exceed this ceiling.
    The tolerances are squared absolute errors, supplied independently of the
    rounding coins. This is a feasibility envelope, not an optimal bit policy.
    """
    if not steps or len(steps) != len(tolerances) or any(t < 0 for t in tolerances):
        raise ValueError("one nonnegative squared tolerance per step is required")
    ceilings = [t / s.query_norm_squared if s.query_norm_squared else None
                for s, t in zip(steps, tolerances, strict=True)]
    for t in range(len(steps) - 2, -1, -1):
        if steps[t + 1].rho and ceilings[t + 1] is not None:
            future = ceilings[t + 1] / steps[t + 1].rho**2
            ceilings[t] = future if ceilings[t] is None else min(ceilings[t], future)
    return tuple(ceilings)


def quantizer(state, bits):
    """Containing power-of-two grid and exact per-coordinate SR variances.

    None denotes an ideal zero-new-error write, not reconstruction of the lost
    reference state. Finite bits encode signed symmetric levels without clips.
    """
    if bits is None:
        return F(0), tuple(F(0) for _ in state)
    if bits not in (4, 8):
        raise ValueError("this gate compares INT4, INT8 and ideal exact writes")
    maximum, limit, spacing = max(map(abs, state)), 2 ** (bits - 1) - 1, F(1)
    if maximum:
        while maximum > limit * spacing:
            spacing *= 2
        while maximum <= limit * spacing / 2:
            spacing /= 2
    variances = []
    for value in state:
        scaled = value / spacing
        remainder = scaled - scaled.numerator // scaled.denominator
        variances.append(spacing**2 * remainder * (1 - remainder))
    return spacing, tuple(variances)


def diagonal_envelopes(steps, tolerances):
    """Coordinate weights protecting every fixed future readout.

    H[t,i] = max_{u>=t} q[u,i]^2 * prod_{r=t+1..u} a[r,i]^2 / tolerance[u].
    The weighted sum <=1 is sufficient, not necessary. It uses diagonal
    transitions; applying it to delta-rule mixing would lose covariances.
    """
    if len(steps) != len(tolerances) or any(t <= 0 for t in tolerances):
        raise ValueError("positive readout tolerances are required")
    result = [tuple(q * q / tolerance for q in step.query)
              for step, tolerance in zip(steps, tolerances, strict=True)]
    for t in range(len(steps) - 2, -1, -1):
        coordinates = zip(result[t], steps[t + 1].diagonal, result[t + 1], strict=True)
        result[t] = tuple(max(current, a * a * following)
                          for current, a, following in coordinates)
    return tuple(result)


def rounding_outcomes(state, spacing):
    if not spacing:
        return [(state, F(1))]
    choices = []
    for value in state:
        scaled = value / spacing
        lower = scaled.numerator // scaled.denominator
        fraction = scaled - lower
        choices.append([(spacing * lower, 1 - fraction)] if not fraction else
                       [(spacing * lower, 1 - fraction), (spacing * (lower + 1), fraction)])
    return [(tuple(value for value, _ in branch),
             product_probability(branch)) for branch in product(*choices)]


def product_probability(branch):
    probability = F(1)
    for _, factor in branch:
        probability *= factor
    return probability


def read_error(query, state, reference):
    coordinates = zip(query, state, reference, strict=True)
    return sum((q * (x - y) for q, x, y in coordinates), F(0))


def enumerate_policy(initial, steps, tolerances, policy):
    """Enumerate all coins, keeping every branch and its predictable ledger.

    A random ledger is NOT a conditional covariance bound. The output claim
    follows from a deterministic ceiling on every branch, fixed transitions,
    independent centered current coins, and the unrolled covariance sum.
    """
    if policy not in ("fixed4", "fixed8", "current", "lookahead", "diagonal", "exact"):
        raise ValueError("unknown policy")
    ceilings = backward_ceilings(steps, tolerances)
    if len(initial) != len(steps[0].diagonal):
        raise ValueError("initial dimension does not match the trace")
    envelopes = diagonal_envelopes(steps, tolerances) if policy == "diagonal" else None
    paths = [(initial, F(0), tuple(F(0) for _ in initial), F(1), ())]
    reference, layers = initial, []
    for t, (step, tolerance) in enumerate(zip(steps, tolerances, strict=True)):
        reference = step.apply(reference)
        target = tolerance / step.query_norm_squared if step.query_norm_squared else None
        cap = ceilings[t] if policy == "lookahead" else target
        next_paths, decisions, post_mse, pre_mse = [], [], F(0), F(0)
        for state, ledger, coordinate_ledger, probability, history in paths:
            updated = step.apply(state)
            inherited = step.rho**2 * ledger
            inherited_coordinates = tuple(
                a * a * p for a, p in zip(step.diagonal, coordinate_ledger, strict=True)
            )
            menu = {"fixed4": (4,), "fixed8": (8,), "exact": (None,)}.get(policy, (4, 8, None))
            for bits in menu:
                spacing, variances = quantizer(updated, bits)
                noise = max(variances)
                next_coordinates = tuple(
                    p + v for p, v in zip(inherited_coordinates, variances, strict=True)
                )
                if policy == "diagonal":
                    weighted = zip(envelopes[t], next_coordinates, strict=True)
                    feasible = sum(h * p for h, p in weighted) <= 1
                else:
                    feasible = cap is None or inherited + noise <= cap
                if policy in ("fixed4", "fixed8", "exact") or feasible:
                    break
            # An exact future write does not erase inherited noise. Record the
            # infeasibility and still evaluate it; never manufacture a reset.
            next_ledger = inherited + noise
            pre_error = read_error(step.query, updated, reference)
            pre_mse += probability * pre_error**2
            decision = dict(history=history, probability=probability, updated=updated,
                            bits=bits, spacing=spacing, coordinate_variances=variances,
                            inherited=inherited, ledger=next_ledger, cap=cap, feasible=feasible,
                            coordinate_ledger=next_coordinates,
                            envelope=envelopes[t] if envelopes else None)
            decisions.append(decision)
            for rounded, conditional in rounding_outcomes(updated, spacing):
                branch_probability = probability * conditional
                error = read_error(step.query, rounded, reference)
                post_mse += branch_probability * error**2
                next_paths.append((rounded, next_ledger, next_coordinates,
                                   branch_probability, history + (rounded,)))
        assert sum((path[3] for path in next_paths), F(0)) == 1
        expected_ledger = sum((path[1] * path[3] for path in next_paths), F(0))
        # This assertion is for the unconditional expectation over all coins.
        assert post_mse <= step.query_norm_squared * expected_ledger
        diagonal_prediction = sum(
            prob * sum(q * q * v for q, v in zip(step.query, variance, strict=True))
            for _, _, variance, prob, _ in next_paths
        )
        assert post_mse == diagonal_prediction
        layers.append(dict(t=t, reference=reference, tolerance=tolerance, ceiling=ceilings[t],
                           post_write_mse=post_mse, pre_write_mse=pre_mse,
                           expected_ledger=expected_ledger, decisions=decisions,
                           outcomes=[dict(state=s, ledger=p, coordinate_ledger=v, probability=w, history=h)
                                     for s, p, v, w, h in next_paths]))
        paths = next_paths
    return layers
