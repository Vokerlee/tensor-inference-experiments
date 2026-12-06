"""Current-cell metadata selection before one integer F2 source transform.

Only additional alignment vs already POT8 encoded source is certified. Initial
quantization, weights and network error are excluded. Metadata/cache arrays are
numerical workspace, not a free hardware observer or retained source buffer.
"""

import numpy as np

from array_evidence_audit import array_identity
from headroom_window_probe import windows
from l1_alignment_headers import certificate as l1_certificate, packets as l1_packets
from producer_fixed_headroom import finish, window_cells
from producer_headroom_headers import ZERO, pack
from producer_zero_headers import ZERO as TAG_ZERO
from winograd_headroom_policy import certificate, reconcile

MODES = ("l1-log", "exponent-only", "energy-log")


class UncertifiedAlignment(ValueError):
    """No permitted headroom meets the declared additional-error bound."""


def headers(tagged, observer):
    """Build headers on producer cells before gathering overlapping windows.

    Exponent-only reuses the quantizer's ZERO tags without reading code values.
    Other observers use quantized code reductions, without original BF16 error
    or residual taps. Header words are alternative16-bit formats, not additive
    metadata planes. Domain checks and hashing are offline verification work.
    """
    grid = tagged.grid
    exponents = grid.exponents.numpy()
    if observer == "exponent-only":
        zero = tagged.headers.numpy() == TAG_ZERO
        logarithm = np.where(zero, ZERO, 12).astype(np.int32)
    else:
        count, _, height, width = grid.codes.shape
        codes = (
            grid.codes.numpy()
            .reshape(count, -1, 128, height, width)
            .transpose(0, 1, 3, 4, 2)
        )
        if observer == "l1-log":
            return l1_packets(codes, exponents)
        if observer != "energy-log":
            raise ValueError("unknown source observer")
        energy = np.square(codes.astype(np.int32)).sum(-1, dtype=np.int32)
        logarithm = np.zeros(energy.shape, np.int32)
        for bit in range(21):
            logarithm = np.where(energy >= (1 << bit), bit, logarithm)
        logarithm = np.where(energy == 0, ZERO, logarithm).astype(np.int32)
    return pack(exponents, logarithm, np.zeros(logarithm.shape, np.int32))


class Provider:
    def __init__(self, tagged, *, observer, tolerance_bits):
        if (
            observer not in MODES
            or type(tolerance_bits) is not int
            or tolerance_bits not in range(1, 16)
        ):
            raise ValueError(
                "a known observer and tolerance2**(-p), p in1..15, required"
            )
        self.grid = tagged.grid
        self.observer = observer
        self.tolerance_bits = tolerance_bits
        self.headers = headers(tagged, observer)
        self.headers.flags.writeable = False
        self.decisions = {}

    def decision(self, first, channels):
        if first in self.decisions:
            return self.decisions[first]
        block = self.headers[:, first // 128 : (first + channels + 127) // 128]
        zero = (15 if self.observer == "l1-log" else ZERO) << 9
        padded = np.pad(
            block,
            ((0, 0), (0, (-block.shape[1]) % 2), (0, 0), (0, 0)),
            constant_values=zero,
        )
        gathered = windows(padded).reshape(4 * len(block), 32)
        choices = np.empty(len(gathered), np.int8)
        references = np.empty(len(gathered), np.int32)
        records = []
        for row, packet in enumerate(gathered):
            for h in range(7):
                if self.observer == "l1-log":
                    result = l1_certificate(packet, h)
                    upper = result.alignment_upper_q32
                else:
                    result = certificate(
                        packet,
                        h,
                        mode=(
                            "exponent-only"
                            if self.observer == "exponent-only"
                            else "compact"
                        ),
                    )
                    upper = result.alignment_error_upper_q32
                lower = result.energy_lower_q32
                if upper <= lower >> (2 * self.tolerance_bits):
                    break
            else:
                raise UncertifiedAlignment(
                    f"window{row}/K{first}: no h0..h6 certifies additional alignment at2**(-{self.tolerance_bits}); no free fallback is substituted"
                )
            choices[row], references[row] = h, result.reference_exponent
            records.append(
                dict(
                    headroom=h,
                    reference_exponent=result.reference_exponent,
                    energy_lower_q32=lower,
                    alignment_upper_q32=upper,
                )
            )
        statistics = dict(
            observer=self.observer,
            tolerance_bits=self.tolerance_bits,
            error_reference="already pixel128 POT8 encoded source; initial producer error excluded",
            producer_packet_shape=list(block.shape),
            producer_packets=block.reshape(-1).tolist(),
            producer_packet_identity=array_identity(block),
            producer_cells_in_patch_grid=int(block.size),
            packet_word_bytes=2,
            source_windows=len(gathered),
            selected_headroom_histogram={
                str(h): int(np.count_nonzero(choices == h)) for h in range(7)
            },
            selections=records,
            unavailable_windows=0,
            decision_contract="current producer metadata only, before a single F2; no weight or receiving product used",
            storage_scope="patch-grid reference metadata and decision cache; overlap and N-panel reuse require paid target storage/service",
        )
        self.decisions[first] = choices, references, statistics
        return self.decisions[first]

    def __call__(self, grid, first):
        if grid is not self.grid:
            raise ValueError("observer headers belong to a different producer grid")
        stripe, codes, exponents = window_cells(grid, first)
        choices, references, statistics = self.decision(first, stripe.shape[1])
        aligned = np.empty(codes.shape, np.int32)
        for h in np.unique(choices):
            selected = choices == h
            values, actual_reference = reconcile(
                codes[selected], exponents[selected], int(h)
            )
            np.testing.assert_array_equal(actual_reference[:, 0], references[selected])
            aligned[selected] = values
        reference = references[:, None]
        # Offline numerical guard; never a deployed selection statistic.
        original = np.ldexp(codes.astype(np.float64), exponents[..., None])
        rebuilt = np.ldexp(aligned.astype(np.float64), reference[..., None, None])
        error = np.square(rebuilt - original).sum((-1, -2))
        energy = np.square(original).sum((-1, -2))
        assert np.all(error <= energy * 2.0 ** (-2 * self.tolerance_bits) * (1 + 1e-12))
        result = finish(
            stripe, first, codes, exponents, aligned, reference, headroom=None
        )
        result.statistics["selection"] = statistics
        return result
