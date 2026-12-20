"""AAMI EC57 heartbeat superclass taxonomy and MIT-BIH symbol mapping.

See docs/decisions.md (AD-06, AD-10) for the full mapping specification.
"""

from typing import Optional

AAMI_CLASSES: tuple[str, ...] = ("N", "S", "V", "F", "Q")

BEAT_SYMBOL_MAP: dict[str, str] = {
    # N: Normal, bundle branch block, and escape beats
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    # S: Supraventricular ectopic beats
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    # V: Ventricular ectopic beats
    "V": "V",
    "E": "V",
    # F: Fusion beats
    "F": "F",
    # Q: Paced, fusion of paced and normal, and unclassifiable beats
    "/": "Q",
    "f": "Q",
    "Q": "Q",
}

NON_BEAT_SYMBOLS: frozenset[str] = frozenset({
    "+", "~", "|", '"', "x", "[", "]", "!",
})


def symbol_to_aami(symbol: str) -> Optional[str]:
    """Map a PhysioNet/MIT-BIH beat annotation symbol to an AAMI EC57 class.

    Returns the mapped AAMI class for symbols in ``BEAT_SYMBOL_MAP``, or ``None``
    for any non-mapped symbol (both known non-beat annotations and unknown symbols).

    Args:
        symbol: Raw annotation symbol string from a WFDB `.atr` file.

    Returns:
        One of ``AAMI_CLASSES`` ("N", "S", "V", "F", "Q"), or ``None`` if the
        symbol is not a mapped beat annotation.
    """
    return BEAT_SYMBOL_MAP.get(symbol)


def is_known_symbol(symbol: str) -> bool:
    """Return True if ``symbol`` is in ``BEAT_SYMBOL_MAP`` or ``NON_BEAT_SYMBOLS``.

    Allows callers (e.g., cross-database compatibility checks on INCART/SVDB) to
    distinguish known non-beat annotations from genuinely unknown symbols.
    """
    return symbol in BEAT_SYMBOL_MAP or symbol in NON_BEAT_SYMBOLS
