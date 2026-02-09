from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Locate the marker cell (value=1), extract the 16x12 block below it, "
            "compute pairwise row differences, and save the deducted plate."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input Excel file path (.xlsx).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output Excel file path (default: <input>_570_deducted.xlsx).",
    )
    parser.add_argument(
        "--sheet",
        default=0,
        help="Sheet name or index (default: 0, first sheet).",
    )
    return parser.parse_args()


def to_int_if_digit(value: str | int) -> str | int:
    if isinstance(value, int):
        return value
    return int(value) if isinstance(value, str) and value.isdigit() else value


def find_marker(df_numeric: pd.DataFrame) -> tuple[int, int]:
    data = df_numeric.to_numpy()
    positions = np.argwhere(data == 1)
    if positions.size == 0:
        raise ValueError("Marker cell with value 1 not found.")
    row, col = positions[0]
    return int(row), int(col)


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    sheet = to_int_if_digit(args.sheet)
    output_path = (
        Path(args.output)
        if args.output
        else input_path.with_name(f"{input_path.stem}_570_deducted.xlsx")
    )

    df = pd.read_excel(input_path, sheet_name=sheet, header=None)
    df_numeric = df.apply(pd.to_numeric, errors="coerce")

    marker_row, marker_col = find_marker(df_numeric)
    start_row = marker_row + 1
    start_col = marker_col
    end_row = start_row + 16
    end_col = start_col + 12

    if end_row > df_numeric.shape[0] or end_col > df_numeric.shape[1]:
        raise ValueError(
            "Data block exceeds sheet bounds. "
            f"Needed rows {start_row}:{end_row}, cols {start_col}:{end_col}, "
            f"sheet shape {df_numeric.shape}."
        )

    block = df_numeric.iloc[start_row:end_row, start_col:end_col]
    if block.shape != (16, 12):
        raise ValueError(
            f"Expected 16x12 data block, got {block.shape} instead."
        )

    odd_rows = block.iloc[0::2].reset_index(drop=True)
    even_rows = block.iloc[1::2].reset_index(drop=True)
    deducted = odd_rows - even_rows

    deducted.to_excel(output_path, index=False, header=False)


if __name__ == "__main__":
    main()
