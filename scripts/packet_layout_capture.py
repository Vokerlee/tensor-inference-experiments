"""Stream packet layout statistics without storing activation/code payloads."""

from contextlib import contextmanager
import gzip
from io import TextIOWrapper
import json

from packet_byte_receiver import Receiver


@contextmanager
def capture(path):
    projection = 0
    with (
        path.open("xb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed,
        TextIOWrapper(compressed, encoding="utf-8") as stream,
    ):

        def factory():
            nonlocal projection
            number = projection
            projection += 1

            def save(record):
                stream.write(
                    json.dumps(
                        dict(projection=number, **record),
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )

            return Receiver(full_sweep=True, on_context=save)

        yield factory
