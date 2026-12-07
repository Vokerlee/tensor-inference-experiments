"""Feed decoded source packets into the exact CPU/CUDA byte-window receiver.

Uniform/binary16/header8 packet controls are offline instrumentation, not three
deployed controllers. Only header8 is decoded into the executed operand. No
packet or activation arrays persist. GENERAL/ARG placement and formatter
throughput remain unimplemented hardware choices.
"""

import hashlib

import numpy as np

from byte_window_packet import encode, encode_uniform, decode
from byte_window_packet_evidence import packet_record, accumulate
from byte_window_receiver import Receiver as WindowReceiver
from cuda_affine_group import prepare
from floating_mean_bypass import FloatingSource
from post_affine_control import AffineEncoding


class Receiver:
    def __init__(self):
        self.inner = WindowReceiver(limit=8, family="header")
        self.current = self.decoded = None
        self.storage = {}
        self.digests = {}
        self.contexts = self.words = 0

    def __call__(self, prepared, weights, scales, *, valid_k, valid_rows):
        if self.current is not prepared:
            floating = isinstance(prepared, FloatingSource)
            source = prepared.device if floating else prepared
            old_low = source.low[:valid_rows].cpu().numpy()
            old_high = source.high[:valid_rows].cpu().numpy()
            assert np.all((old_high == 0) | (old_high == 1))
            original = old_low.astype(np.int32) + 128 + 256 * old_high.astype(np.int32)
            codes = original[:, :valid_k]
            z = 128 - source.centers[:valid_rows].cpu().numpy().astype(np.int32)
            steps = source.steps[:valid_rows].cpu().numpy()
            offset = prepared.offset.reshape(-1)[:valid_rows] if floating else None
            packets = {
                "uniform": encode_uniform(codes, z, steps, offset=offset),
                "binary16": encode(
                    codes, z, steps, limit=16, family="binary", offset=offset
                ),
                "header8": encode(
                    codes, z, steps, limit=8, family="header", offset=offset
                ),
            }
            self.latest = {}
            for name, packet in packets.items():
                record = packet_record(
                    packet, codes, z, steps, offset, full_alignment_check=True
                )
                self.latest[name] = record
                accumulate(self.storage.setdefault(name, {}), record, panels=0)
                checksum = self.digests.setdefault(name, hashlib.sha256())
                checksum.update(len(packet.payload).to_bytes(8, "little"))
                checksum.update(packet.payload)
            decoded = decode(packets["header8"].payload)
            # Invalid K lanes represent source zero and have exact zero weights.
            # Preserve their original affine codes rather than quantizing again.
            padded = np.broadcast_to(
                decoded.zero_point[:, None], (valid_rows, 256)
            ).copy()
            padded[:, :valid_k] = decoded.codes
            assert np.array_equal(padded, original)
            self.decoded = prepare(
                AffineEncoding(
                    padded[None],
                    decoded.steps[None],
                    None,
                    -decoded.zero_point[None].astype(np.int16),
                    "zero-point9-unsigned",
                ),
                device=source.low.device,
            )
            if floating:
                self.decoded = FloatingSource(self.decoded, decoded.offset[None])
            self.current = prepared
            self.contexts += 1
            self.words += codes.size
        for name, record in self.latest.items():
            for layout in ("stream", "row_aligned"):
                target = self.storage[name][layout + "_arg_read_beats"]
                for width, count in record[layout + "_beats"].items():
                    target[width] += count
        return self.inner(
            self.decoded, weights, scales, valid_k=valid_k, valid_rows=valid_rows
        )

    def report(self):
        work = self.inner.report()
        work["packet_storage"] = self.storage
        work["packet_evidence"] = dict(
            contexts=self.contexts,
            source_code_words=self.words,
            compact_reference_code_words_verified=3 * self.words,
            aligned_reference_code_words_verified=9 * self.words,
            forwarded_decoded_code_words=self.words,
            length_prefixed_packet_sha256={
                name: value.hexdigest() for name, value in self.digests.items()
            },
            scope="Three offline packet controls, one actually forwarded decoded operand; statistics only persist. Read beats repeat per N panel without a free decoded tile cache. Fixed physical ports and original BF16 preservation remain separate contracts.",
        )
        return work
