"""Enumerate a small exact precision-decision problem with restricted observations.

This is a finite mathematical diagnostic, not a neural benchmark or accelerator
implementation. Cost labels are abstract; observation and hardware costs are
not measured. No new models or captures are used.
"""

import argparse
from dataclasses import asdict
import gzip
from itertools import product
import json
from pathlib import Path

from array_evidence_audit import digest
from decision_information import audit_partition, cheapest_action
from experiment_evidence import source_provenance


ROOT = Path(__file__).resolve().parents[1]
VALUES = (-16, -7, -3, -1, 0, 1, 3, 7, 16)
WEIGHT = ((1, 1, 1, 1), (1, -1, 2, -2))
BITS = (2, 3, 4, 16)
QUANTUM_DENOMINATOR = 16


def nearest_even_units(value: int, step: int) -> int:
    quotient, remainder = divmod(abs(value), step)
    quotient += 2 * remainder > step or (2 * remainder == step and quotient % 2)
    return (-1 if value < 0 else 1) * quotient * step


def quantize_units(values: tuple[int, ...], bits: int) -> tuple[list[int], int]:
    if bits == 16:
        return list(values), 1
    step = 1
    maximum = max(map(abs, values))
    limit = (1 << (bits - 1)) - 1
    while maximum > step * limit:
        step *= 2
    result = [nearest_even_units(value, step) for value in values]
    assert all(abs(value // step) <= limit for value in result)
    return result, step


def response(values):
    return [sum(a * b for a, b in zip(row, values)) for row in WEIGHT]


def squared_norm(values):
    return sum(value * value for value in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.relative_to(ROOT / 'results')
    provenance = source_provenance(ROOT, (
        Path(__file__).name, 'decision_information.py', 'experiment_evidence.py',
        'array_evidence_audit.py'
    ))
    output.mkdir(parents=True, exist_ok=False)
    gram = [[sum(a * b for a, b in zip(left, right)) for right in WEIGHT]
            for left in WEIGHT]
    assert gram == [[4, 0], [0, 10]]
    states = []
    for values in product(VALUES, repeat=4):
        quantized, scales, errors, residuals = [], [], [], []
        for bits in BITS:
            candidate, step = quantize_units(values, bits)
            delta = [a - b for a, b in zip(candidate, values)]
            error = squared_norm(response(delta))
            residual = squared_norm(delta)
            assert error <= 10 * residual
            quantized.append(candidate)
            scales.append(step)
            errors.append(error)
            residuals.append(residual)
        states.append(dict(input=list(values), reference=response(values),
                           quantized=quantized, steps=scales,
                           error_squared=errors, residual_squared=residuals))

    observations = {
        'blind': [()] * len(states),
        'histogram': [tuple(sorted(row['input'])) for row in states],
        'histogram_first': [(tuple(sorted(row['input'])), row['input'][0])
                            for row in states],
        'histogram_first_two': [(tuple(sorted(row['input'])), *row['input'][:2])
                                for row in states],
        'full_input': [tuple(row['input']) for row in states],
    }
    curves, decisions = [], {}
    for budget_units in (1, 2, 4):
        threshold = budget_units * budget_units
        masks = [sum((error <= threshold) << index
                     for index, error in enumerate(row['error_squared']))
                 for row in states]
        audits = {name: audit_partition(masks, values, BITS)
                  for name, values in observations.items()}
        oracle = sum(BITS[cheapest_action(mask, BITS)] for mask in masks)
        fixed, info = audits['blind'].total_cost, audits['histogram'].total_cost
        previous = fixed
        for name, audit in audits.items():
            assert oracle <= audit.total_cost <= previous
            assert all(mask & (1 << action) for mask, action in
                       zip(masks, audit.selected_actions))
            previous = audit.total_cost
            decisions[f'{budget_units}:{name}'] = audit.selected_actions
        assert audits['full_input'].total_cost == oracle
        bound_masks = [sum((10 * error <= threshold) << index
                           for index, error in enumerate(row['residual_squared']))
                       for row in states]
        bound_actions = [cheapest_action(mask, BITS) for mask in bound_masks]
        bound_cost = sum(BITS[action] for action in bound_actions)
        assert bound_cost >= info
        assert all(mask & (1 << action) for mask, action in zip(masks, bound_actions))
        opportunity = fixed - oracle
        information_gap = info - oracle
        conservatism = bound_cost - info
        assert fixed - bound_cost == opportunity - information_gap - conservatism
        summary = {}
        for name, audit in audits.items():
            record = asdict(audit)
            record.pop('selected_actions')
            summary[name] = record
        curves.append(dict(budget_units=budget_units, threshold_squared=threshold,
                           partitions=summary, oracle_total_cost=oracle,
                           bound_total_cost=bound_cost, action_opportunity=opportunity,
                           information_gap=information_gap, certificate_gap=conservatism))
        decisions[f'{budget_units}:operator_norm_bound'] = bound_actions

    evidence = dict(quantum_denominator=QUANTUM_DENOMINATOR, weight=WEIGHT,
                    action_labels=BITS, abstract_costs=BITS, states=states,
                    decisions=decisions)
    attachment = output / 'evidence.json.gz'
    attachment.write_bytes(gzip.compress(
        json.dumps(evidence, separators=(',', ':'), sort_keys=True).encode(), mtime=0
    ))
    report = dict(status='complete', **provenance, state_count=len(states),
                  scope=__doc__, domain_values=VALUES, dimension=4,
                  quantum_denominator=QUANTUM_DENOMINATOR, weight=WEIGHT, gram=gram,
                  squared_operator_norm=10, action_labels=BITS, abstract_costs=BITS,
                  statistics=attachment.name, statistics_sha256=digest(attachment),
                  curves=curves, limitations=[
                      'Complete finite constructed domain only; no unseen neural-input guarantee',
                      'Exact unbounded integer arithmetic; no deployed finite-word implementation',
                      'Histograms are information ceilings, not proposed free hardware observers',
                      'Abstract bit labels exclude observer, buffering, switching and system costs',
                      'No native systolic throughput, task quality, energy or novelty claim',
                  ])
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(status='complete', states=len(states), budgets=len(curves))))


if __name__ == '__main__':
    main()
