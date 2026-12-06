"""Measure the fixed range-only rule on the established matched sources.

Existing seven-control statistics remain in the hash-bound parent; only the
new rule's per-row errors are saved, without duplicate old control arrays.
"""

from functools import partial

from microscale_source_observer import observe
from probe_microscale_sources import main
from probe_range_format_vision import FAMILY
from range_format_source import POLICY, encode


if __name__ == "__main__":
    cases = (POLICY,)
    main(
        observer=partial(observe, policies=cases, encoder=encode),
        cases=cases,
        extra_sources=(*FAMILY.sources, "probe_range_format_sources.py"),
    )
