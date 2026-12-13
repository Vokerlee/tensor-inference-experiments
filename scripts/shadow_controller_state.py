"""Eager/deferred native-state recovery with owned, bounded wire receipts.

The byte budget covers the encoded recovery transcript, including recipe,
checkpoint and current-state fields. Python heap, temporary numerical arrays
and audit-event copies have additional costs; no physical memory claim follows.
Only the fixed deterministic, output-storage-only stream contract is supported.
"""

from hashlib import sha256
import struct

import numpy as np

from semantic_join_certificates import bf16, encode, encoding_enclosure, observer_update
from shadow_stream_arithmetic import RECIPES, from_word16, maximum, ordered_reference, word16


HEADER = struct.Struct("<BHHHHBI")
CHECKPOINT = struct.Struct("<IHB")
CURRENT = struct.Struct("<IHHHB")
KNOWN = struct.Struct("<BIBBH")
UNKNOWN = struct.Struct("<BIBBB")
POLICIES = {"eager": 0, "deferred": 1}
REGISTRY = b"".join(struct.pack("<BHH", recipe.identifier, word16(recipe.weight), word16(recipe.bias))
                    for recipe in RECIPES)
BASE_BYTES = HEADER.size + len(REGISTRY) + CHECKPOINT.size + CURRENT.size
KNOWN_BYTES = KNOWN.size + 32
UNKNOWN_BYTES = UNKNOWN.size + 256 + 32
CONTRACT = dict(observer="bf16-after-conversion", scale_source="current-maximum",
                raw_fanout=False, producer_mode_dependent=False,
                score_source="certified-encoded-interface", rounding="deterministic-rne")


def input_bytes(source):
    if source.shape != (1, 128) or source.dtype != np.float32 or not np.isfinite(source).all():
        raise ValueError("finite M1 K128 source required")
    words = source.view(np.uint32)
    if np.any(words & 0xFFFF):
        raise ValueError("BF16 source receipt required")
    return (words >> 16).astype("<u2").tobytes()


def decode_input(payload):
    if len(payload) != 256:
        raise ValueError("a complete owned BF16 row is required")
    result = (np.frombuffer(payload, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(1, 128)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite receipt source")
    return result


def parse_receipts(payload):
    records, offset = [], 0
    while offset < len(payload):
        kind = payload[offset]
        if kind not in (0, 1):
            raise ValueError("unknown recovery receipt kind")
        size = KNOWN_BYTES if kind == 0 else UNKNOWN_BYTES
        packet = payload[offset:offset + size]
        if len(packet) != size or sha256(packet[:-32]).digest() != packet[-32:]:
            raise ValueError("truncated or changed receipt")
        if kind == 0:
            _, step, previous, following, observed = KNOWN.unpack_from(packet)
            if from_word16(observed) < 0:
                raise ValueError("negative maximum receipt")
            record = dict(kind="known", step=step, previous=previous, following=following,
                          maximum_word=observed, bytes=size)
        else:
            _, step, recipe, previous, following = UNKNOWN.unpack_from(packet)
            if recipe >= len(RECIPES):
                raise ValueError("unknown immutable recipe version")
            source = packet[UNKNOWN.size:-32]
            decode_input(source)
            record = dict(kind="source", step=step, recipe=recipe, previous=previous,
                          following=following, input_hex=source.hex(), bytes=size)
        if step < 1 or previous not in (0, 1) or following not in (0, 1):
            raise ValueError("invalid receipt step or mode")
        records.append(record)
        offset += size
    return records


def parse_snapshot(payload):
    if len(payload) < BASE_BYTES:
        raise ValueError("missing recovery state fields")
    version, k, n, lower, upper, policy, budget = HEADER.unpack_from(payload)
    if (version, k, n, lower, upper) != (1, 128, 128, word16(0.5), word16(2.0)):
        raise ValueError("changed stream/observer contract")
    if policy not in (0, 1) or budget < BASE_BYTES or len(payload) > budget:
        raise ValueError("invalid serialized recovery budget")
    offset = HEADER.size
    if payload[offset:offset + len(REGISTRY)] != REGISTRY:
        raise ValueError("changed immutable weight/bias registry")
    offset += len(REGISTRY)
    checkpoint = CHECKPOINT.unpack_from(payload, offset)
    offset += CHECKPOINT.size
    current = CURRENT.unpack_from(payload, offset)
    offset += CURRENT.size
    records = parse_receipts(payload[offset:])
    checkpoint_step, checkpoint_word, checkpoint_mode = checkpoint
    step, candidate, low, high, mode = current
    if checkpoint_mode not in (0, 1) or mode not in (0, 1):
        raise ValueError("invalid checkpoint/current mode")
    if not (0 <= from_word16(low) <= from_word16(candidate) <= from_word16(high)):
        raise ValueError("candidate outside native shadow interval")
    if from_word16(checkpoint_word) < 0 or checkpoint_step + len(records) != step:
        raise ValueError("invalid causal history length")
    previous_step, previous_mode = checkpoint_step, checkpoint_mode
    for record in records:
        if record["step"] != previous_step + 1 or record["previous"] != previous_mode:
            raise ValueError("receipt history is not causally consecutive")
        previous_step, previous_mode = record["step"], record["following"]
    if previous_mode != mode:
        raise ValueError("current mode differs from committed history")
    if not records and (checkpoint_word, checkpoint_mode, low, candidate) != (high, mode, high, high):
        raise ValueError("empty history lacks an exact checkpoint")
    return dict(policy=policy, budget=budget, checkpoint=list(checkpoint), current=list(current),
                records=records, encoded_bytes=len(payload))


class ShadowController:
    def __init__(self, policy, *, budget=512, contract=None):
        if policy not in POLICIES or not isinstance(budget, int) or not BASE_BYTES <= budget < 2**32:
            raise ValueError("valid policy and feasible encoded transcript budget required")
        if contract is not None and contract != CONTRACT:
            raise ValueError("unmodeled state, observer, scale, producer or resource dependency")
        self.policy, self.budget = policy, budget
        self.state = np.float32(1)
        self.low = self.high = np.float32(1)
        self.mode = self.step = 0
        self.checkpoint = (0, word16(1), 0)
        self.history = bytearray()
        self.queries = []
        self.counters = dict(data_gate_calls=0, native_observer_calls=0, causal_replay_updates=0,
                             reference_calls=0, reference_products=0, reference_additions=0,
                             receipt_bytes_written=0, receipt_bytes_read=0, retired_receipt_bytes=0,
                             receipt_hash_input_bytes=0, encoded_retention_peak=BASE_BYTES,
                             recovery_events=0, certified_checkpoint_events=0)

    def snapshot(self):
        header = HEADER.pack(1, 128, 128, word16(0.5), word16(2), POLICIES[self.policy], self.budget)
        current = CURRENT.pack(self.step, word16(self.state), word16(self.low), word16(self.high), self.mode)
        return header + REGISTRY + CHECKPOINT.pack(*self.checkpoint) + current + bytes(self.history)

    def _update(self, observed, state, mode):
        self.counters["native_observer_calls"] += 1
        updated, next_mode = observer_update(observed, state=state, mode=mode)
        return np.float32(updated), int(next_mode)

    def _query(self, source, recipe_id, source_step, trigger_step, reason):
        recipe = RECIPES[recipe_id]
        # This callback owns its source and computes H from it. It has no
        # parameter or global containing the diagnostic reference trajectory.
        result = ordered_reference(source, recipe)
        observed = maximum(result)
        self.counters["reference_calls"] += 1
        self.counters["reference_products"] += 128 * 128
        self.counters["reference_additions"] += 128 * (129 + int(bool(recipe.bias)))
        self.queries.append(dict(source_step=source_step, trigger_step=trigger_step,
                                 recipe=recipe_id, reason=reason, maximum_word=word16(observed),
                                 input_hex=input_bytes(source).hex(), products=128 * 128,
                                 additions=128 * (129 + int(bool(recipe.bias)))))
        return result, observed

    def _restore_previous(self, trigger_step, reason):
        records = parse_receipts(bytes(self.history))
        self.counters["receipt_bytes_read"] += len(self.history)
        self.counters["receipt_hash_input_bytes"] += sum(record["bytes"] - 32 for record in records)
        previous_step, state_word, mode = self.checkpoint
        state = from_word16(state_word)
        for record in records:
            if record["step"] != previous_step + 1 or record["previous"] != mode:
                raise ValueError("stale or reordered recovery history")
            if record["kind"] == "source":
                _, observed = self._query(decode_input(bytes.fromhex(record["input_hex"])),
                                          record["recipe"], record["step"], trigger_step, reason)
            else:
                observed = from_word16(record["maximum_word"])
            state, mode = self._update(observed, state, mode)
            self.counters["causal_replay_updates"] += 1
            if mode != record["following"]:
                raise ValueError("reference replay contradicts a committed mode certificate")
            previous_step = record["step"]
        if previous_step != self.step:
            raise ValueError("missing causal recovery prefix")
        return state, mode

    def _checkpoint(self):
        self.counters["retired_receipt_bytes"] += len(self.history)
        self.history.clear()
        self.checkpoint = (self.step, word16(self.state), self.mode)

    def process(self, recipe_id, source, candidate, error):
        """Consume declared C output and a valid H/C allowance for this source."""
        if not isinstance(recipe_id, int) or not 0 <= recipe_id < len(RECIPES):
            raise ValueError("known immutable recipe required")
        input_bytes(source)
        before = self.snapshot()
        if not (0 <= self.low <= self.state <= self.high) or self.mode not in (0, 1):
            raise ValueError("stale or invalid current controller state")
        step, previous_mode = self.step + 1, self.mode
        self.counters["data_gate_calls"] += 1
        gates = {4: encoding_enclosure(candidate, error, 4)}
        observed_low = gates[4]["amax_lower"][0]
        observed_high = gates[4]["amax_upper"][0]
        low, low_mode = self._update(observed_low, self.low, previous_mode)
        high, high_mode = self._update(observed_high, self.high, previous_mode)
        candidate_state, candidate_mode = self._update(maximum(candidate), self.state, previous_mode)
        if not low <= candidate_state <= high:
            raise ValueError("stale or unsound native-state interval")
        mode_ok = low_mode == high_mode == candidate_mode
        state_ok = low == high

        def data_gate(mode):
            bits = 4 if mode == 0 else 8
            if bits not in gates:
                self.counters["data_gate_calls"] += 1
                gates[bits] = encoding_enclosure(candidate, error, bits)
            return bool(gates[bits]["data"][0])

        reason = None
        if not mode_ok:
            reason = "mode"
        elif self.policy == "eager" and not state_ok:
            reason = "state"
        elif not data_gate(candidate_mode):
            reason = "data"
        exact_maximum = bool(gates[4]["exact_max"][0])
        size = KNOWN_BYTES if exact_maximum else UNKNOWN_BYTES
        if reason is None and not state_ok and BASE_BYTES + len(self.history) + size > self.budget:
            reason = "budget"
        original = dict(low_word=word16(low), high_word=word16(high),
                        mode_low=low_mode, mode_high=high_mode, mode_certified=mode_ok,
                        complete_state_certified=bool(state_ok),
                        maximum_low=word16(observed_low), maximum_high=word16(observed_high))
        used_reference = False
        chosen = candidate
        if reason is not None:
            state, mode = self._restore_previous(step, reason)
            current_reference = None
            if exact_maximum:
                observed = observed_low
            else:
                current_reference, observed = self._query(source, recipe_id, step, step, reason)
            state, mode = self._update(observed, state, mode)
            if not data_gate(mode):
                if current_reference is None:
                    current_reference, actual_max = self._query(source, recipe_id, step, step, "data")
                    if word16(actual_max) != word16(observed):
                        raise ValueError("exact maximum certificate contradicted by fallback")
                chosen, used_reference = current_reference, True
            self.state = self.low = self.high = state
            self.mode, self.step = mode, step
            self.counters["recovery_events"] += 1
            self._checkpoint()
        else:
            self.state, self.low, self.high = candidate_state, low, high
            self.mode, self.step = candidate_mode, step
            if state_ok:
                self.counters["certified_checkpoint_events"] += 1
                self._checkpoint()
            else:
                if exact_maximum:
                    payload = KNOWN.pack(0, step, previous_mode, self.mode, word16(observed_low))
                else:
                    payload = UNKNOWN.pack(1, step, recipe_id, previous_mode, self.mode) + input_bytes(source)
                packet = payload + sha256(payload).digest()
                self.history.extend(packet)
                self.counters["receipt_bytes_written"] += len(packet)
                self.counters["receipt_hash_input_bytes"] += len(payload)
        self.counters["encoded_retention_peak"] = max(
            self.counters["encoded_retention_peak"], BASE_BYTES + len(self.history))
        bits = 4 if self.mode == 0 else 8
        codes, header, reconstructed = encode(bf16(chosen), bits)
        after = self.snapshot()
        return dict(raw=chosen, codes=codes, header=header, reconstruction=reconstructed,
                    state=self.state, mode=self.mode, bits=bits, interval=(self.low, self.high),
                    enclosure=gates[4],
                    event=dict(step=step, recipe=recipe_id, before=before.hex(), after=after.hex(),
                               original=original, recovery=reason, reference_data_used=used_reference,
                               counters=dict(self.counters)))
