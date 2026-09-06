"""Generic input utility for loading ECG signal arrays and CSV files.

ASSUMPTIONS FOR PHASE 1:
1. Signal format is single-lead time series (one value per sample).
2. CSV files may be headerless (pure numeric column) or contain a header row.
3. Common voltage column names: 'voltage', 'ecg', 'val', 'signal', 'lead_ii', 'mlii'.
4. Multi-column CSVs without a unique recognized ECG voltage header require an explicit
   column name or integer index to prevent silent column guessing.
5. Production-grade multi-format sniffing is deferred to later phases.
"""

from io import StringIO
from pathlib import Path
from typing import Optional, Union, TextIO
import numpy as np


KNOWN_VOLTAGE_COLUMNS = (
    "voltage",
    "ecg",
    "signal",
    "lead_ii",
    "mlii",
    "val",
    "amplitude",
)


def load_signal_from_array(signal: Union[np.ndarray, list, tuple]) -> np.ndarray:
    """Converts an array-like input to a 1D float64 NumPy array.

    Args:
        signal: Input sequence or array.

    Returns:
        1D float64 NumPy array.

    Raises:
        ValueError: If input cannot be converted to numeric float64.
    """
    arr = np.asarray(signal, dtype=np.float64)
    return np.squeeze(arr)


def load_signal_from_csv(
    filepath_or_buffer: Union[str, Path, TextIO],
    column: Optional[Union[str, int]] = None,
    delimiter: str = ",",
) -> np.ndarray:
    """Loads a single-channel 1D ECG signal from a CSV file or file-like buffer.

    Args:
        filepath_or_buffer: Path to the CSV file or an open text stream.
        column: Optional column name (str) or zero-based column index (int) to extract.
        delimiter: CSV delimiter character (default: ',').

    Returns:
        1D float64 NumPy array of signal amplitudes.

    Raises:
        FileNotFoundError: If the file does not exist.
        TypeError: If column is neither str, int, nor None.
        ValueError: If the CSV is empty, malformed, column is ambiguous, or specified column is missing/out-of-bounds.
    """
    if isinstance(column, bool):
        raise TypeError(f"column must be str, int, or None, got bool")

    if isinstance(filepath_or_buffer, (str, Path)):
        path = Path(filepath_or_buffer)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
    else:
        content = filepath_or_buffer.read()

    cleaned = content.strip()
    if not cleaned:
        raise ValueError("CSV input is empty.")

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        raise ValueError("CSV input contains no valid data lines.")

    first_line = lines[0]
    tokens = [t.strip() for t in first_line.split(delimiter)]
    num_cols = len(tokens)

    # Check if first line is a header (contains non-numeric tokens)
    has_header = False
    for tok in tokens:
        try:
            float(tok)
        except ValueError:
            has_header = True
            break

    if has_header:
        headers = [t.lower() for t in tokens]
        data_lines = lines[1:]
        if not data_lines:
            raise ValueError("CSV contains header but no numeric data rows.")

        if column is not None:
            if isinstance(column, int):
                if column < 0 or column >= num_cols:
                    raise ValueError(
                        f"Column index {column} is out of bounds for CSV with {num_cols} columns."
                    )
                target_col_idx = column
            elif isinstance(column, str):
                col_lower = column.lower()
                if col_lower not in headers:
                    raise ValueError(
                        f"Requested column '{column}' not found in CSV headers: {tokens}"
                    )
                target_col_idx = headers.index(col_lower)
            else:
                raise TypeError(
                    f"column must be str, int, or None, got {type(column).__name__}"
                )
        else:
            if num_cols == 1:
                target_col_idx = 0
            else:
                matches = [i for i, h in enumerate(headers) if h in KNOWN_VOLTAGE_COLUMNS]
                if len(matches) == 1:
                    target_col_idx = matches[0]
                else:
                    raise ValueError(
                        f"Ambiguous multi-column CSV: could not automatically identify a unique ECG voltage column. "
                        f"Found headers: {tokens}. Please specify the target column by name (str) or index (int)."
                    )
    else:
        # Headerless CSV
        data_lines = lines
        if column is not None:
            if isinstance(column, int):
                if column < 0 or column >= num_cols:
                    raise ValueError(
                        f"Column index {column} is out of bounds for CSV with {num_cols} columns."
                    )
                target_col_idx = column
            elif isinstance(column, str):
                raise ValueError(
                    f"Column name '{column}' specified but CSV has no header. Use an integer column index instead."
                )
            else:
                raise TypeError(
                    f"column must be str, int, or None, got {type(column).__name__}"
                )
        else:
            if num_cols == 1:
                target_col_idx = 0
            else:
                raise ValueError(
                    f"Ambiguous multi-column headerless CSV with {num_cols} columns. "
                    f"Please specify the target column by integer index (e.g., column=0)."
                )

    values = []
    for line_idx, line in enumerate(data_lines, start=2 if has_header else 1):
        parts = [p.strip() for p in line.split(delimiter)]
        if target_col_idx >= len(parts):
            raise ValueError(
                f"Row {line_idx} has {len(parts)} columns, expected at least {target_col_idx + 1}."
            )
        val_str = parts[target_col_idx]
        try:
            values.append(float(val_str))
        except ValueError as exc:
            raise ValueError(
                f"Non-numeric value '{val_str}' at row {line_idx}, column {target_col_idx}: {exc}"
            ) from exc

    return np.array(values, dtype=np.float64)
