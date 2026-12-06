"""Live integer source-error format selection with one receiving INT8 product.

Both fixed gates are controls, not established novel algorithms or energy wins.
The certified variant bounds ideal source SSE, never receiving/task error.
"""

from dataclasses import replace

from lattice_format_selection import CERTIFIED, PROXY, encode
from probe_integer_microscale_vision import FAMILY as BASE
from probe_lowbit_extension_vision import main


FAMILY = replace(
    BASE,
    cases=(*BASE.cases, PROXY, CERTIFIED),
    encoder=encode,
    scope=__doc__,
    sources=(
        *BASE.sources,
        "lattice_format_selection.py",
        "probe_lattice_format_vision.py",
    ),
    source_contract="current-source integer4/POT5; extra fine lattice reference; proxy D0<0 or source certificate D0+L1margin<0; otherwise direct POT5",
    limitations=(
        *BASE.limitations,
        "Three original-source encodings, integer score work and an extra mode byte per K group are charged. No receiving GEMM selects the mode; both formats use one ordinary INT8 product and POT retirement. The CPU score uses INT64 as an oracle, not proposed hardware INT64 arithmetic.",
        "The certificate compares ideal source SSE with POT5 on identical inputs, not with nonbinary linear5 and not with receiving/network error. Proxy-only selection lacks even that source guarantee. Both fixed gates precede model results; no thresholds are fitted.",
    ),
)


if __name__ == "__main__":
    main(FAMILY)
