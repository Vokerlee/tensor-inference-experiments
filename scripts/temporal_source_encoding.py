"""Source representations and explicit observer ledgers for temporal replay."""

import torch
import torch.nn.functional as functional
from math import gcd

from causal_video_samples import spatial_rows
from continuation_codec import encode as encode_cells, quantize as quantize_cells
from continuation_grid import ProducerCells, encode as encode_producer, source_receiver_backend
from temporal_source_screen import encode_source, encode_source_candidates


class SourceReader:
    def __init__(self, source, *, block=256, order="channel-major", codec="bf16",
                 header_format="bf16", placement="window", pixel_batch=4096, share_ranges=False,
                 producer_maximum_group=32):
        supplied = isinstance(source, ProducerCells)
        if codec not in ("bf16", "cells8", "continuation9") or (codec != "bf16" and not supplied and source.dtype != torch.bfloat16):
            raise ValueError("encoded source cells require original BF16 operands")
        if header_format not in ("bf16", "class12") or (codec == "bf16" and header_format != "bf16"):
            raise ValueError("packed range headers require an encoded source representation")
        if placement not in ("window", "producer"):
            raise ValueError("window or producer source placement required")
        if placement == "producer" and (codec == "bf16" or order != "tap-major" or header_format != "class12"):
            raise ValueError("producer encoding requires tap-major encoded cells and class12 headers")
        if share_ranges and codec != "bf16":
            raise ValueError("raw source-range sharing is a BF16 baseline control")
        if source_receiver_backend() == "engine" and (placement != "producer" or codec != "continuation9"):
            raise ValueError("native receiver requires producer continuation9 placement")
        if supplied and (placement != 'producer' or codec != 'continuation9'
                         or source_receiver_backend() != 'engine' or source.continuation is None
                         or source.group != gcd(producer_maximum_group, source.shape[1])):
            raise ValueError('preencoded source requires matching producer grouping and native continuation receiving')
        self.block, self.order, self.codec = block, order, codec
        self.header_format, self.placement = header_format, placement
        self.share_ranges = share_ranges
        self.grid = source if supplied else (encode_producer(source, pixel_batch=pixel_batch, with_continuation=codec == "continuation9",
                                     maximum_group=producer_maximum_group)
                     if placement == "producer" else None)
        self.source = source if self.grid is None else None
        self.statistics = {"activation_groups_observed": 0, "source_values_max_observed": 0,
                           "receiver_raw_groups_quantized": 0, "shared_source_ranges": share_ranges}
        if codec != "bf16":
            self.statistics.update(source_codec=codec, source_header_format=header_format,
                                   source_encoding_placement=placement, source_cell_groups_observed=0,
                                   receiver_groups_from_headers=0, receiver_values_recoded=0,
                                   source_payload_bytes=0, source_bf16_bytes_equivalent=0,
                                   source_byte_scope="sum of lowered source batches before N reuse")
        if self.grid is not None:
            ledger = self.grid.statistics()
            observed = ledger["producer_observed_cells"]
            self.statistics.update(ledger)
            self.statistics.update(activation_groups_observed=observed, source_cell_groups_observed=observed,
                                   source_values_max_observed=ledger["producer_source_values"],
                                   source_payload_bytes=ledger["producer_payload_bytes"],
                                   source_bf16_bytes_equivalent=ledger["producer_bf16_bytes_equivalent"],
                                   source_byte_scope=(ledger["producer_scope"] if supplied else "one supplied padded native-call source"),
                                   receiver_source_cells_requested=0)

    def native_read(self, positions, *, first_frame, frames, widths):
        candidates, index_bytes = self.grid.native_candidates(positions, first_frame=first_frame,
                                                             frames=frames, widths=widths, block=self.block)
        self.statistics["producer_receiver_backend"] = "engine"
        self.statistics["receiver_cell_index_bytes_materialized"] = (
            self.statistics.get("receiver_cell_index_bytes_materialized", 0) + index_bytes)
        self.statistics["receiver_source_cells_requested"] += frames * positions.numel() * 9 * self.grid.shape[1] // self.grid.group
        for _, exponents in candidates.values():
            self.record_recoding(exponents.numel())
        return candidates

    def encoded_window(self, positions, *, first_frame, frames):
        if self.grid is None or source_receiver_backend() == "engine":
            raise ValueError("explicit encoded windows require the Torch producer receiver")
        cells = self.grid.windows(positions, first_frame=first_frame, frames=frames, block=self.block)
        self.statistics["receiver_source_cells_requested"] += frames * positions.numel() * 9 * self.grid.shape[1] // self.grid.group
        return cells

    def record_recoding(self, groups):
        self.statistics["receiver_groups_from_headers"] += groups
        self.statistics["receiver_values_recoded"] += groups * self.block

    def read(self, positions, *, height, width, first_frame, frames, widths):
        widths = tuple(dict.fromkeys(widths))
        if not widths or any(bits not in (6, 7, 8) for bits in widths) or frames not in (3, 4):
            raise ValueError("nonempty supported precision candidates and three/four source frames required")
        if self.grid is not None and source_receiver_backend() == "engine":
            return self.native_read(positions, first_frame=first_frame, frames=frames, widths=widths)
        cells = None
        if self.grid is not None:
            cells = self.encoded_window(positions, first_frame=first_frame, frames=frames)
        else:
            values = spatial_rows(self.source, positions, height, width, first_frame, frames, order=self.order)
            # A constant fourth zero is an encoder-interface placeholder for
            # native singletons, never consumed or charged as source data.
            encoded_values = values if frames == 4 else torch.cat((values, torch.zeros_like(values[:1])))
            if self.codec != "bf16":
                padded = functional.pad(encoded_values, (0, (-encoded_values.shape[-1]) % self.block))
                cells = encode_cells(padded, with_continuation=self.codec == "continuation9",
                                     header_format=self.header_format)
                groups = frames * positions.numel() * (padded.shape[-1] // self.block)
                observed = groups * (self.block // cells.group)
                self.statistics["source_cell_groups_observed"] += observed
                self.statistics["activation_groups_observed"] += observed
                self.statistics["source_values_max_observed"] += groups * self.block
                side = self.block // 8 if self.codec == "continuation9" else 0
                header = (3 * ((self.block // cells.group + 1) // 2) if self.header_format == "class12"
                          else 2 * self.block // cells.group)
                self.statistics["source_payload_bytes"] += groups * (self.block + side + header)
                self.statistics["source_bf16_bytes_equivalent"] += groups * self.block * 2
        if cells is None and self.share_ranges:
            candidates = encode_source_candidates(encoded_values, widths, self.block)
            groups = frames * positions.numel() * candidates[widths[0]][1].shape[-1]
            self.statistics["activation_groups_observed"] += groups
            self.statistics["source_values_max_observed"] += groups * self.block
            self.statistics["receiver_raw_groups_quantized"] += groups * len(widths)
            return candidates
        candidates = {}
        for bits in widths:
            if cells is None:
                codes, exponent = encode_source(encoded_values, bits, self.block)
                groups = frames * positions.numel() * exponent.shape[-1]
                self.statistics["activation_groups_observed"] += groups
                self.statistics["source_values_max_observed"] += groups * self.block
                self.statistics["receiver_raw_groups_quantized"] += groups
            else:
                codes, exponent = quantize_cells(cells, bits, block=self.block)
                groups = frames * positions.numel() * exponent.shape[-1]
                self.record_recoding(groups)
            candidates[bits] = (codes, exponent)
        return candidates
