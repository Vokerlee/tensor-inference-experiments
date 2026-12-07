"""Select decoder operators from previously bound shape/support contracts.

Selection uses hardware geometry, not activation statistics, labels or layer
quality. All chosen operators must have sixteen active F2 coordinates.
"""

SCOPES = ("ordinary-c512", "ordinary-full-k")


def select(contracts, scope, crop):
    if scope not in SCOPES:
        raise ValueError("a declared decoder operator scope is required")
    layers = []
    size = crop["latent_size"]
    original_h, original_w = crop["original_input_shape"][-2:]
    for key, contract in contracts.items():
        shape = contract["shape"]
        c, n = shape["channels"], shape["outputs"]
        eligible = (
            len(contract["active_planes"]) == 16
            and all(contract["active_planes"])
            and (
                c == n == 512
                if scope == "ordinary-c512"
                else c >= 256 and c % 256 == 0 and n % 128 == 0
            )
        )
        if not eligible:
            continue
        h, w = shape["height"] * size, shape["width"] * size
        if h % original_h or w % original_w:
            raise ValueError("crop must give integral selected operator dimensions")
        h, w = h // original_h, w // original_w
        if h % 4 or w % 4:
            raise ValueError("selected operators need complete four-output regions")
        for name in contract["layers"]:
            layers.append(
                dict(
                    layer=name,
                    contract=key,
                    input_shape=[1, c, h, w],
                    output_shape=[1, n, h, w],
                )
            )
    if not layers or len({r["layer"] for r in layers}) != len(layers):
        raise ValueError("nonempty unique selected operators required")
    return dict(
        scope=scope,
        layers=layers,
        criterion="full F2 support and declared K/N geometry; no activation calibration",
    )
