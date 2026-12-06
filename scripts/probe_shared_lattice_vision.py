"""Whole-model integer selection with an actual shared current-source frontend.

The source range observer remains; query and score work are integer operations.
No physical buffer packing, target energy or novel rounding mode is claimed.
"""

from dataclasses import replace

from probe_lattice_format_vision import FAMILY as BASE
from probe_lowbit_extension_vision import main
from shared_lattice_selection import encode


FAMILY = replace(
    BASE,
    encoder=encode,
    scope=__doc__,
    sources=(
        *BASE.sources,
        "quarter_lattice_source.py",
        "shared_lattice_selection.py",
        "probe_shared_lattice_vision.py",
    ),
    source_contract="same fixed lattice proxy/certificate, current range base, single FP32 bit decode to quarter RTO then integer candidate/score queries",
    limitations=(
        *BASE.limitations[:-2],
        BASE.limitations[-1],
        "Shared lattice modes independently observe the current group maximum, then decode source bits once and perform integer G32 range/candidate queries. They do not execute the direct source encoder for verification. The legacy total_encoder_values field still counts three produced value queries; separate shared fields record full-source bit decodes and integer work. It does not imply three physical source reads or a3x energy gain.",
        "Proposed ten-bit carrier payload bytes are logical intermediates summed over calls; the actual NumPy container is padded INT16. Neither metric is physical traffic or peak buffer capacity. Raw source-range retention, candidate storage, score/ROM service, metadata, port scheduling and clocks remain costs.",
    ),
)


if __name__ == "__main__":
    main(FAMILY)
