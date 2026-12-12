"""Exploratory held-out-operator decisions, not probabilistic safety certificates."""

from fractions import Fraction as F


BITS = (4, 6, 8, 16)


def fit_multiplier(scores, targets, indices):
    factor = F(1)
    for i in indices:
        for score, target in zip(scores[i], targets[i], strict=True):
            if not score and target:
                return None
            if score:
                factor = max(factor, target / score)
    return factor


def choose(scores, multiplier, budget_squared):
    if multiplier is not None:
        for mode, value in enumerate(scores):
            if multiplier * value <= budget_squared:
                return mode
    return 3


def evaluate(scores, targets, groups, widths, budgets):
    """One factor across bits; whole receiving operators stay outside training."""
    targets = [[F(v) for v in row] for row in targets]
    if not targets or any(len(row) != 3 or any(v < 0 for v in row) for row in targets):
        raise ValueError('Nonnegative three-candidate targets required')
    n = len(targets)
    if len(groups) != n or len(widths) != n or any(v < 1 for v in widths):
        raise ValueError('Complete operator identities and positive source widths required')
    operator_ids = sorted(set(groups))
    if len(operator_ids) < 2:
        raise ValueError('At least two independent receiving operators required')
    if any(len({widths[i] for i in range(n) if groups[i] == g}) != 1 for g in operator_ids):
        raise ValueError('One source width per receiving operator required for matched-rate comparison')
    summaries, decisions = [], []
    for name, matrix in scores.items():
        matrix = [[F(v) for v in row] for row in matrix]
        if len(matrix) != n or any(len(row) != 3 or any(v < 0 for v in row) for row in matrix):
            raise ValueError('Complete nonnegative score matrix required')
        for group in operator_ids:
            train = [i for i in range(n) if groups[i] != group]
            test = [i for i in range(n) if groups[i] == group]
            learned = fit_multiplier(matrix, targets, train)
            for calibration, factor in [('unit', F(1)), ('training_max', learned)]:
                for epsilon in budgets:
                    if F(epsilon) <= 0:
                        raise ValueError('Positive budget required')
                    tolerance = F(epsilon)**2
                    actions = [-1]*n
                    for i in test:
                        actions[i] = choose(matrix[i], factor, tolerance)
                    counts = [sum(actions[i] == b for i in test) for b in range(4)]
                    violations = [sum(targets[i][b] > tolerance for i in test) for b in range(3)] + [0]
                    unsafe = sum(actions[i] < 3 and targets[i][actions[i]] > tolerance for i in test)
                    fixed = next((b for b in range(3) if all(targets[i][b] <= tolerance for i in train)), 3)
                    oracle = [next((b for b in range(3) if targets[i][b] <= tolerance), 3) for i in test]
                    summaries.append(dict(score=name, held_out_operator=group, calibration=calibration,
                        multiplier=str(factor) if factor is not None else None, epsilon=str(F(epsilon)),
                        training_rows=len(train), test_rows=len(test), action_counts=counts,
                        unsafe_rows=int(unsafe), fixed_mode_unsafe_rows=violations,
                        source_payload_bits=sum(int(widths[i])*BITS[actions[i]] for i in test),
                        bf16_payload_bits=sum(int(widths[i])*16 for i in test),
                        trained_fixed_bits=BITS[fixed], trained_fixed_unsafe_rows=violations[fixed],
                        trained_fixed_payload_bits=sum(int(widths[i])*BITS[fixed] for i in test),
                        oracle_payload_bits=sum(int(widths[i])*BITS[b] for i,b in zip(test,oracle,strict=True)),
                        matched_rate_expected_unsafe_rows=str(F(sum(c*v for c,v in zip(counts,violations,strict=True)),len(test))),
                        decision_index=len(decisions)))
                    decisions.append(actions)
    return summaries, decisions
