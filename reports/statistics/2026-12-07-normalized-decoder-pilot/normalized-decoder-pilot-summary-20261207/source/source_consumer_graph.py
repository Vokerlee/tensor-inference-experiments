"""Conservative FX-visible consumers for pointwise-writer/Conv2d experiments.

This describes graph uses, not arbitrary Python side effects or alias analysis.
Only non-inplace pointwise module writers and directly supported dense3x3 matrix
consumers are eligible. External inputs and other consumers retain their formats.
"""

import inspect
from pathlib import Path

import torch
from torch.fx import Tracer

from array_evidence_audit import digest

POINTWISE = (torch.nn.SiLU, torch.nn.ReLU, torch.nn.GELU)


class LeafTracer(Tracer):
    def is_leaf_module(self, module, qualified_name):
        return True


def matrix_consumer(module):
    return (
        isinstance(module, torch.nn.Conv2d)
        and module.kernel_size == (3, 3)
        and module.stride == (1, 1)
        and module.padding == (1, 1)
        and module.dilation == (1, 1)
        and module.groups == 1
    )


def analyze(block):
    graph = LeafTracer().trace(block)
    records, convolutions = [], []
    for node in graph.nodes:
        target = node.target
        if callable(target):
            target = target.__module__ + "." + target.__qualname__
        records.append(
            dict(
                name=node.name,
                operation=node.op,
                target=str(target),
                users=[u.name for u in node.users],
            )
        )
        if node.op != "call_module" or not matrix_consumer(
            block.get_submodule(node.target)
        ):
            continue
        if len(node.args) != 1 or not hasattr(node.args[0], "users"):
            raise ValueError(
                "one explicit tensor source per supported convolution required"
            )
        source = node.args[0]
        users = list(source.users)
        other = [
            u.name
            for u in users
            if u.op != "call_module"
            or not matrix_consumer(block.get_submodule(u.target))
        ]
        writer = (
            block.get_submodule(source.target) if source.op == "call_module" else None
        )
        pointwise = isinstance(writer, POINTWISE) and not getattr(
            writer, "inplace", False
        )
        hooks = bool(
            writer is not None and (writer._forward_hooks or writer._forward_pre_hooks)
        )
        eligible = bool(pointwise and not hooks and users and not other)
        convolutions.append(
            dict(
                target=node.target,
                source_node=source.name,
                source_operation=source.op,
                source_target=str(source.target),
                source_users=[u.name for u in users],
                other_consumers=other,
                writer_target=source.target if eligible else None,
                writer_eligible=eligible,
            )
        )
    path = inspect.getsourcefile(type(block))
    return dict(
        block_type=type(block).__module__ + "." + type(block).__qualname__,
        library_source_sha256=(digest(Path(path)) if path else None),
        nodes=records,
        convolutions=convolutions,
        scope="FX-visible direct uses; non-inplace pointwise writers and supported dense3x3 consumers only; no general alias/side-effect proof",
    )


def selected_plan(decoder, names):
    """Use actual graph producer/users, without assigning roles from conv names."""
    plans, layers = {}, {}
    selected = set(names)
    for name in names:
        parent, _, child = name.rpartition(".")
        if not parent:
            raise ValueError("selected layers require an explicit parent block")
        if parent not in plans:
            plans[parent] = analyze(decoder.get_submodule(parent))
        rows = [r for r in plans[parent]["convolutions"] if r["target"] == child]
        if len(rows) != 1:
            raise ValueError(
                "selected convolution is not a direct supported block node"
            )
        row = dict(rows[0])
        row["writer_target"] = (
            parent + "." + row["writer_target"] if row["writer_target"] else None
        )
        # All consumers of a patched writer must themselves be selected.
        if row["writer_eligible"]:
            calls = [
                node
                for node in plans[parent]["nodes"]
                if node["operation"] == "call_module"
                and node["target"] == row["source_target"]
            ]
            if len(calls) != 1:
                row.update(writer_eligible=False, writer_target=None)
        if row["writer_eligible"]:
            source = row["source_node"]
            consumers = [
                parent + "." + r["target"]
                for r in plans[parent]["convolutions"]
                if r["source_node"] == source
            ]
            if not set(consumers) <= selected:
                row.update(writer_eligible=False, writer_target=None)
        layers[name] = row
    return dict(blocks=plans, layers=layers)
