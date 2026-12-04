#!/usr/bin/env python
"""
Helpers shared by the long read scripts (lr_junction_counts.py and
lr_subisoform_counts.py) and by leafcutter-cluster --longread.
"""

import gzip
import sys
from typing import Iterable, List, TextIO

import pandas as pd


def message(text: str) -> None:
    """Print a progress message to stderr.

    Args:
        text (str): The message, without a trailing newline.

    Returns:
        None
    """
    sys.stderr.write(text + "\n")


def open_text(path: str) -> TextIO:
    """Open a plain or gzipped text file for reading.

    Args:
        path (str): Path to the file; gzipped if it ends in .gz.

    Returns:
        TextIO: The file, opened in text mode.
    """
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path)


def guess_separator(path: str) -> str:
    """Guess the column separator of a table from its header line.

    Args:
        path (str): Path to the table (plain or gzipped).

    Returns:
        str: A tab if the header line has tabs, otherwise the regular
            expression for any whitespace.
    """
    with open_text(path) as f:
        first_line = f.readline()
    return "\t" if "\t" in first_line else r"\s+"


def whole_numbers_as_int(df: pd.DataFrame) -> pd.DataFrame:
    """Turn float columns that only hold whole numbers into integer columns.

    This makes them print as 5 rather than 5.0.

    Args:
        df (pd.DataFrame): Table to convert; changed in place.

    Returns:
        pd.DataFrame: The same table, with the converted columns.
    """
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            values = df[col].dropna()
            if (values == values.round()).all():
                df[col] = df[col].astype(
                    "Int64"
                )  # "Int64" allows missing values
    return df


def write_tsv(df: pd.DataFrame, path: str, header: bool = True) -> None:
    """Write a table as tab separated text, missing values written as NA.

    Args:
        df (pd.DataFrame): Table to write.
        path (str): Output file path.
        header (bool): Whether to write the column names.

    Returns:
        None
    """
    whole_numbers_as_int(df).to_csv(
        path, sep="\t", index=False, header=header, na_rep="NA"
    )


def join_by_group(
    group_idx: Iterable[int], values: Iterable, n_groups: int
) -> List[str]:
    """Join the unique values of each group with commas.

    Values are kept in the order they appear.

    Args:
        group_idx (Iterable[int]): Group number of each value,
            0 .. n_groups - 1.
        values (Iterable): The values, one per entry of group_idx.
        n_groups (int): Number of groups.

    Returns:
        List[str]: One comma separated string per group.
    """
    pairs = pd.DataFrame(
        {"group": group_idx, "value": values}
    ).drop_duplicates()
    joined = [[] for _ in range(n_groups)]
    for g, v in zip(
        pairs["group"].tolist(), pairs["value"].astype(str).tolist()
    ):
        joined[g].append(v)
    return [",".join(v) for v in joined]


def read_count_matrix(
    count_file: str, counts_suffix: str = "_counts"
) -> pd.DataFrame:
    """Read the transcript count matrix.

      column 1                   = transcript ID (must match transcript_id
                                   in the GTF)
      columns ending in <suffix> = one per sample, e.g. HepG2_rep1_counts
    Everything else (including _cpm columns) is ignored, and only the columns
    that are needed are parsed.

    Args:
        count_file (str): Path to the count matrix (plain or gzipped).
        counts_suffix (str): Suffix of the sample count columns.

    Returns:
        pd.DataFrame: trans_id and one column per sample, named without the
            suffix.
    """
    sep = guess_separator(count_file)
    header = pd.read_csv(count_file, sep=sep, nrows=0).columns
    id_col = header[0]
    count_cols = [c for c in header[1:] if c.endswith(counts_suffix)]

    if len(count_cols) == 0:
        sys.exit(
            "ERROR: no columns ending in '"
            + counts_suffix
            + "' in "
            + count_file
            + "; each sample needs a column named <sample>"
            + counts_suffix
        )

    samples = [c[: len(c) - len(counts_suffix)] for c in count_cols]
    if len(set(samples)) < len(samples) or "" in samples:
        sys.exit(
            "ERROR: sample names in "
            + count_file
            + " must be unique and not empty"
        )

    counts = pd.read_csv(
        count_file, sep=sep, usecols=[id_col] + count_cols, dtype={id_col: str}
    )
    counts = counts[[id_col] + count_cols]
    counts.columns = ["trans_id"] + samples

    counts[samples] = counts[samples].fillna(0)  # missing count = 0
    return counts
