"""Restore the earlier producer capsule from retained, byte-identical ZIP records.

This copies compressed byte ranges; it neither imports arrays nor recompresses
their content. Restoration is independent of the installed zlib version.
"""

import argparse
import base64
import gzip
from hashlib import sha256
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    output = parser.parse_args().output
    directory = Path(__file__).resolve().parent
    base = (directory / 'evidence.zip').read_bytes()
    recipe = json.loads(gzip.decompress((directory / 'producer-only-capsule-recipe.json.gz').read_bytes()))
    if recipe['version'] != 1 or sha256(base).hexdigest() != recipe['base_sha256']:
        raise ValueError('Retained base identity changed')
    result = bytearray()
    for piece in recipe['pieces']:
        if 'base_range' in piece:
            start, length = piece['base_range']
            if start < 0 or length <= 0 or start + length > len(base):
                raise ValueError('Invalid retained byte range')
            result.extend(base[start:start + length])
        else:
            result.extend(base64.b64decode(piece['literal'], validate=True))
        if len(result) > 8 * 1024**2:
            raise ValueError('Restored capsule exceeds its limit')
    if len(result) != recipe['result_bytes'] or sha256(result).hexdigest() != recipe['result_sha256']:
        raise ValueError('Restored capsule identity changed')
    with output.open('xb') as stream:
        stream.write(result)


if __name__ == '__main__':
    main()
