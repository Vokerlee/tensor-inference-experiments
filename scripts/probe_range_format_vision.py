"""Complete-model range-only codebook selection, without local error scoring."""

from dataclasses import replace

from probe_lowbit_extension_vision import main
from probe_shared_lattice_vision import FAMILY as BASE
from range_format_source import POLICY, encode


FAMILY = replace(
    BASE,
    cases=(*BASE.cases, POLICY),
    encoder=encode,
    scope=__doc__,
    sources=(*BASE.sources, "range_format_source.py", "probe_range_format_vision.py"),
    source_contract="current K256 beta contains amax/120; G32 contained FP4 factor1/2 if amax<=12beta/24beta, otherwise direct POT5; all modes decode to one common signed8 fine base",
    limitations=(
        "Known FP4/POT codebooks and standard range/codebook geometry; not a new format family or established novel controller. No activation calibration, labels, sensitivity metadata, fine-reference error score or extra receiving GEMM selects a mode.",
        "The range-only route uses one bounded quarter-carrier bit decode, two declared G32 range comparisons and one selected integer query per value. Other available control cases retain their original encoders and costs. Original range retention, carrier/buffering, quantizer and decoder ports are not free.",
        "Contained FP4 factors1/2 weakly dominate POT5 source error on identical inputs. This is not a receiving-error or complete-model quality guarantee. Other integer factors and clipped FP4 extrema are intentionally not selected by this rule.",
        "Two-bit G32 modes and full5 fallback groups are proposed byte inventories, not emitted packets. The existing POT5 LOW4/sparse-extension layout is an explicit stronger storage control; do not compare only with dense five-bit codes. All candidates use the same proposed ordinary INT8 receiver, not a four-bit hardware speedup.",
    ),
)


if __name__ == "__main__":
    main(FAMILY)
