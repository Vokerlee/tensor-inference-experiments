"""Live integer microscale factors under a common binary source anchor.

The E2M1/integer-scale format family is established. This experiment evaluates
cheap current-activation max/threshold rules and their complete-network effect.
It uses the ordinary INT8 receiver, not an implemented narrow-MAC architecture.
"""

from dataclasses import replace

from integer_microscale_source import CEIL_POLICY, POLICY, encode
from probe_lowbit_extension_vision import main
from probe_microscale_vision import FAMILY as BASE


FAMILY = replace(
    BASE,
    cases=(*BASE.cases, POLICY, CEIL_POLICY),
    encoder=encode,
    scope=__doc__,
    source_contract="current-K256 POT beta>=amax/120; G32 factors1..10 by nearest integer or containing ceiling; exact-threshold E2M1 RNE, decoded integer magnitude<=120",
    sources=(
        *BASE.sources,
        "probe_integer_microscale_vision.py",
        "integer_microscale_source.py",
    ),
    limitations=(
        "Known integer-scale/E2M1 family applied to current activations; not a new identity, standard MXFP4 encoding or a proven novel controller. Source inputs and learned weights are not calibrated for this rule.",
        "Nearest factors can clip microgroup extrema; ceiling factors avoid that but can overshoot. Both decoded integer ranges fit120 without an overflow fallback within the declared normal-grid domain. Unsupported extreme domains reject explicitly.",
        "Counters distinguish logical3-comparison value encoding and4-comparison microfactor search from padded reference slots. CPU float64 normalization is an exact semantic reference; no hardware float64 unit is proposed. Diagnostic clipping counts do not select a mode.",
        "I16 base headers are retained for consistency with previous POT controls. Packed4 codes and4-bit microfactor sizes are inventories, not emitted packets or physical transactions. Input decoding, range collection, threshold/decoder ROM ports and retained groups remain costs.",
        "Current numerical execution expands to INT8. It establishes no4-bit core energy benefit, narrow partial-sum implementation or changed array throughput. Proposed short-dot/scaling hardware remains a separate unimplemented variant.",
    ),
)


if __name__ == "__main__":
    main(FAMILY)
