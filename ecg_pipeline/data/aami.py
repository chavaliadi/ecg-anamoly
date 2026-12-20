"""AAMI EC57 heartbeat superclass taxonomy and MIT-BIH symbol mapping.

See docs/decisions.md (AD-06, AD-10) for the full mapping specification.
"""

from typing import Optional

AAMI_CLASSES: tuple[str, ...] = ("N", "S", "V", "F", "Q")


def symbol_to_aami(symbol: str) -> Optional[str]:
    """Map a PhysioNet/MIT-BIH beat annotation symbol to an AAMI EC57 class.

    Expected mapping (AD-10):
        - "N": "N", "L", "R", "e", "j"
        - "S": "A", "a", "J", "S"
        - "V": "V", "E"
        - "F": "F"
        - "Q": "/", "f", "Q"
        - Non-beat annotations (e.g., "+", "~", "|", '"', "x", "[", "]", "!"): None

    Args:
        symbol: Raw annotation symbol string from a WFDB `.atr` file.

    Returns:
        One of ``AAMI_CLASSES`` ("N", "S", "V", "F", "Q"), or ``None`` if the
        symbol is a non-beat annotation to be excluded.
    """
    raise NotImplementedError(
        "TODO: implement AAMI EC57 symbol_to_aami mapping (see AD-10 in docs/decisions.md)"
    )
