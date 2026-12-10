"""Independently replay every state and decision in the finite diagnostic.

Uses Fraction rounding and set intersections. Imports no producer, policy
evaluator, numerical library or model code. Verifies only the declared domain.
"""

import argparse
from collections import defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / 'report.json').read_text())
    attachment = args.directory / report['statistics']
    assert sha256(attachment.read_bytes()).hexdigest() == report['statistics_sha256']
    payload = json.loads(gzip.decompress(attachment.read_bytes()))
    costs = (2, 3, 4, 16)
    weight = ((1, 1, 1, 1), (1, -1, 2, -2))
    values = (-16, -7, -3, -1, 0, 1, 3, 7, 16)
    assert report['status'] == 'complete'
    assert report['domain_values'] == list(values)
    assert payload['action_labels'] == payload['abstract_costs'] == list(costs)
    assert payload['weight'] == [list(row) for row in weight]
    assert payload['quantum_denominator'] == report['quantum_denominator'] == 16
    assert len(payload['states']) == report['state_count'] == 9 ** 4
    assert report['gram'] == [[4, 0], [0, 10]]
    assert report['squared_operator_norm'] == 10
    expected_inputs = product(values, repeat=4)
    for row, expected in zip(payload['states'], expected_inputs):
        assert row['input'] == list(expected)
        original = [Fraction(value, 16) for value in expected]
        reference = [sum(a * b for a, b in zip(output, original)) for output in weight]
        assert row['reference'] == [int(value * 16) for value in reference]
        for index, bits in enumerate(costs):
            step = Fraction(1, 16)
            if bits != 16:
                limit = 2 ** (bits - 1) - 1
                while max(map(abs, original)) > limit * step:
                    step *= 2
                quantized = [round(value / step) * step for value in original]
            else:
                quantized = original
            assert row['steps'][index] == step * 16
            assert row['quantized'][index] == [int(value * 16) for value in quantized]
            difference = [a - b for a, b in zip(quantized, original)]
            response = [sum(a * b for a, b in zip(output, difference)) for output in weight]
            error = sum(value * value for value in response) * 256
            residual = sum(value * value for value in difference) * 256
            assert error == row['error_squared'][index]
            assert residual == row['residual_squared'][index]
            assert error <= 10 * residual

    states = payload['states']
    output = []
    for curve, budget in zip(report['curves'], (1, 2, 4)):
        assert curve['budget_units'] == budget
        threshold = budget * budget
        assert curve['threshold_squared'] == threshold
        safe = [{index for index, error in enumerate(row['error_squared'])
                 if error <= threshold} for row in states]
        observation_maps = {
            'blind': lambda row: (),
            'histogram': lambda row: tuple(sorted(row['input'])),
            'histogram_first': lambda row: (tuple(sorted(row['input'])), row['input'][0]),
            'histogram_first_two': lambda row: (tuple(sorted(row['input'])), *row['input'][:2]),
            'full_input': lambda row: tuple(row['input']),
        }
        totals = {}
        for name, observe in observation_maps.items():
            groups = defaultdict(list)
            for index, row in enumerate(states):
                groups[observe(row)].append(index)
            actions = [-1] * len(states)
            total = ambiguous = 0
            witness = None
            for indices in groups.values():
                available = set.intersection(*(safe[index] for index in indices))
                selected = min(available, key=lambda index: (costs[index], index))
                first = indices[0]
                differing = next((index for index in indices if safe[index] != safe[first]), None)
                if differing is not None:
                    ambiguous += 1
                    if witness is None:
                        witness = dict(states=[first, differing], safe_masks=[
                            sum(2 ** action for action in safe[first]),
                            sum(2 ** action for action in safe[differing]),
                        ], intersection=sum(2 ** action for action in available),
                                       selected_action=selected)
                for index in indices:
                    assert selected in safe[index]
                    actions[index] = selected
                total += costs[selected] * len(indices)
            expected = dict(cells=len(groups), total_cost=total,
                            ambiguous_cells=ambiguous, ambiguity_witness=witness)
            assert curve['partitions'][name] == expected
            assert payload['decisions'][f'{budget}:{name}'] == actions
            totals[name] = total
        bound_actions = [min((index for index, error in enumerate(row['residual_squared'])
                              if 10 * error <= threshold), key=lambda index: costs[index])
                         for row in states]
        assert payload['decisions'][f'{budget}:operator_norm_bound'] == bound_actions
        bound = sum(costs[index] for index in bound_actions)
        oracle = sum(min(costs[index] for index in permitted) for permitted in safe)
        opportunity = totals['blind'] - oracle
        gap = totals['histogram'] - oracle
        conservatism = bound - totals['histogram']
        assert curve['oracle_total_cost'] == oracle
        assert curve['bound_total_cost'] == bound
        assert curve['action_opportunity'] == opportunity
        assert curve['information_gap'] == gap
        assert curve['certificate_gap'] == conservatism
        assert totals['blind'] - bound == opportunity - gap - conservatism
        assert list(totals.values()) == sorted(totals.values(), reverse=True)
        assert totals['full_input'] == oracle
        output.append(dict(budget_units=budget, information_gap=gap,
                           certificate_gap=conservatism))
    assert len(report['curves']) == 3
    assert len(payload['decisions']) == 18
    print(json.dumps(dict(status='complete', independently_replayed_states=len(states),
                          exact_state_action_pairs=len(states) * len(costs), curves=output)))


if __name__ == '__main__':
    main()
