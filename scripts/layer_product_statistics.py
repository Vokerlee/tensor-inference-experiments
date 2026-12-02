"""Attribute an active product-counter context to individual layer records.

Each wrapped operator must append exactly one matching call record. This
wrapper observes aggregate execution counters; it does not inspect operands,
certify zero masks, or infer chip timing and energy.
"""

from contextlib import contextmanager

from zero_product_rows import execution_snapshot


@contextmanager
def record_layer_products(layers, calls):
    original = {name: layer.forward for name, layer in layers.items()}

    def replacement(name, forward):
        def wrapped(*args, **kwargs):
            first = len(calls)
            before = execution_snapshot()
            result = forward(*args, **kwargs)
            if before is not None:
                after = execution_snapshot()
                if (
                    after is None
                    or len(calls) != first + 1
                    or calls[first]["layer"] != name
                ):
                    raise ValueError(
                        "one matching layer record and stable counter scope required"
                    )
                calls[first]["product_execution"] = {
                    key: after[key] - value for key, value in before.items()
                }
            return result

        return wrapped

    try:
        for name, layer in layers.items():
            layer.forward = replacement(name, original[name])
        yield
    finally:
        for name, layer in layers.items():
            layer.forward = original[name]
