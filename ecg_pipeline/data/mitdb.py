"""MIT-BIH Arrhythmia Database record loader.

Uses a lazy `wfdb` import inside `load_record` so importing this module does
not require `wfdb` or any network access.
"""

from pathlib import Path
from typing import Optional, Union

import numpy as np

MITDB_EXPECTED_FS = 360
REQUIRED_LEAD = "MLII"


def load_record(
    record_id: Union[int, str],
    pn_dir: str = "mitdb",
    data_dir: Optional[Union[str, Path]] = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load a MIT-BIH record's MLII signal and `.atr` beat annotations.

    Selects the lead strictly by channel name (`'MLII'`), verifies `fs == 360`,
    and returns `(signal, beat_samples, symbols)`.

    Args:
        record_id: MIT-BIH record identifier (e.g., `100` or `"100"`).
        pn_dir: PhysioNet database directory name when streaming remotely
            (ignored if `data_dir` is provided). Defaults to `"mitdb"`.
        data_dir: Optional local directory containing downloaded MIT-BIH files.

    Returns:
        Tuple of:
            - signal: 1D float64 array of the MLII channel in physical units.
            - beat_samples: 1D int64 array of annotation sample indices.
            - symbols: List of raw annotation symbol strings.

    Raises:
        ImportError: If `wfdb` is not installed.
        ValueError: If `'MLII'` channel is missing, `fs != 360`, or signal data
            is unavailable.
    """
    try:
        import wfdb  # type: ignore[import-not-found]  # Lazy import: keep module importable without [research] extras
    except ImportError as exc:
        raise ImportError(
            "wfdb is required for load_record(). Install with: pip install -e '.[research]'"
        ) from exc

    rec_name = str(record_id).strip()
    if data_dir is not None:
        record_path = str(Path(data_dir) / rec_name)
        record = wfdb.rdrecord(record_path)
        annotation = wfdb.rdann(record_path, extension="atr")
    else:
        record = wfdb.rdrecord(rec_name, pn_dir=pn_dir)
        annotation = wfdb.rdann(rec_name, extension="atr", pn_dir=pn_dir)

    if record.fs != MITDB_EXPECTED_FS:
        raise ValueError(
            f"Record {rec_name} has sampling rate fs={record.fs} Hz, "
            f"expected {MITDB_EXPECTED_FS} Hz."
        )

    if record.p_signal is None:
        raise ValueError(f"Record {rec_name} contains no physical signal data (p_signal is None).")

    sig_names = [name.strip() for name in record.sig_name]
    if REQUIRED_LEAD not in sig_names:
        raise ValueError(
            f"Record {rec_name} is missing required channel '{REQUIRED_LEAD}' "
            f"(available channels: {sig_names})."
        )

    mlii_idx = sig_names.index(REQUIRED_LEAD)
    signal = np.asarray(record.p_signal[:, mlii_idx], dtype=np.float64)
    beat_samples = np.asarray(annotation.sample, dtype=np.int64)
    symbols = list(annotation.symbol)

    return signal, beat_samples, symbols
