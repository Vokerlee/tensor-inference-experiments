#!/usr/bin/env python3
"""Compare source128/source256 while retaining the same complete computation."""

import argparse
from pathlib import Path

from report_backend_replay import generate as generate_archive_comparison
from source_group_replay import compare


def generate(archives, pairs, output):
    return generate_archive_comparison(archives, pairs, output, comparator=compare, comparison_kind='source-group')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, action='append', required=True)
    parser.add_argument('--pair', action='append', required=True, metavar='CURRENT=REFERENCE')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    pairs = [value.split('=') for value in args.pair]
    if any(len(pair) != 2 or not all(pair) for pair in pairs):
        parser.error('each --pair must name CURRENT=REFERENCE')
    generate(args.archive, pairs, args.output)


if __name__ == '__main__':
    main()
