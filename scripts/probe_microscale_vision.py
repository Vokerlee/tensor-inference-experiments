"""Full-network live E2M1 source-scale folding with an explicit INT8 fallback.

Both MLP projections change. Fine32 scales are folded into one INT8 K256 operand
only when represented values fit exactly; otherwise the held original source
uses direct POT8. F4G256 and uniform5/6/8 separate codebook, grouping and fallback
effects. An additional direct linear5 control uses containing FP32 source steps.
All paths use the same fixed W8 and actual grouped integer products.
"""

from microscale_source import encode
from probe_lowbit_extension_vision import ExperimentFamily, main


FAMILY = ExperimentFamily(
    cases=(
        "native",
        "weights8",
        "uniform8",
        "uniform6",
        "uniform5",
        "linear5",
        "f4g256",
        "f4g32-fallback8",
    ),
    encoder=encode,
    scope=__doc__,
    source_contract="current-source E2M1, explicit containing POT G32/G256; exact signed8 scale folding per K256 or direct original-source POT8 fallback; linear5 uses containing FP32 current-group steps",
    arithmetic="CPU INT8 dot/INT32 -> FP32 W-step multiply -> POT source rescale or explicit FP32 source-step multiply -> ordered K256 FP32 sum -> bias",
    sources=(
        "probe_microscale_vision.py",
        "microscale_source.py",
        "activation_policies.py",
        "linear_source5.py",
    ),
    limitations=(
        "The existing engine E2M1 reference is reused with explicit containing POT scales. This is NOT a complete OCP MXFP4/NVFP4 quantizer or a claim of native FP4 hardware support. Engine source is pinned by the producer revision's submodule commit.",
        "FP4 metadata and compressed shift-layout bytes are proposed inventories, not emitted packets or physical transactions. Expanded codes consume the same INT8 receiver, not an assumed INT4 K512 array.",
        "The exact guard uses source-code range/exponents only. Failed folding pays FP4 trial plus direct8 encoding; the original group must remain available (up to1024B at FP32), with queue/ports/control additional. NumPy reference arrays are not a physical buffer implementation.",
        "Represented FP4 input values are preserved on accepted folds. A single integer dot then FP32 rescaling need not match a different per-G32 FP32 sum order; the declared integer graph and independent INT64 tests define the receiving reference.",
        "reference_fp4_quantizer_padded_values counts the engine reference's active block slots; fine_encoder_values counts logical source visits. Neither count is target cycles or energy. No receiving GEMM selects the mode.",
        "linear5 is a standard calibration-free direct quantizer, not a new method. Its FP32 source-scale header and additional output multiplication are charged separately from POT exponent adjustment; no equal target cost is assumed.",
    ),
)


if __name__ == "__main__":
    main(FAMILY)
