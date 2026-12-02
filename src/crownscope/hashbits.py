"""Bit operations on the 64-bit difference hashes used for media (see extractors/media.py)."""
from __future__ import annotations

_MIRROR_ROW = tuple(sum((((b >> (7 - c)) & 1) ^ 1) << c for c in range(8)) for b in range(256))


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def mirror(h: int) -> int:
    """The hash of the left-right mirrored image, computed from the hash alone.

    Each of the 8 rows holds whether a pixel is brighter than its right neighbour. Mirroring reverses the row, and
    turns "brighter than the right" into "darker than the left", so each bit is also inverted. Equal neighbouring
    pixels (a tie, bit 0 both ways) make it approximate, not exact.
    """
    out = 0
    for row in range(8):
        out = (out << 8) | _MIRROR_ROW[(h >> (8 * (7 - row))) & 0xFF]
    return out
