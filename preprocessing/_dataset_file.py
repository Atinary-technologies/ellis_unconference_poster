"""The functions that all build scripts use: a download with a hash check, and the dataset file.

Run a build script from the repository root: ``uv run preprocessing/build_<dataset_id>.py``.
Python then puts this directory on the import path. Thus a build script imports this module
by its name only.
"""

from __future__ import annotations

import hashlib
import pathlib
import urllib.request

import pandas as pd

DATASETS_DIR = pathlib.Path(__file__).resolve().parents[1] / "data" / "datasets"
REPLICATE_COUNT_COLUMN = "replicate_count"


def download_checked(url: str, expected_digest: str, algorithm: str = "sha256") -> bytes:
    """Return the bytes at ``url``, after a check of their hash.

    Args:
        url: The file to download.
        expected_digest: The hash of the file, as a hexadecimal string.
        algorithm: The hash algorithm, for example ``"sha256"``, or ``"md5"`` if the source
            publishes only an md5 hash.

    Raises:
        ValueError: If the hash of the file is not ``expected_digest``. Thus a source that
            moved or changed cannot change a dataset without an error.
    """
    with urllib.request.urlopen(url) as response:  # noqa: S310 (fixed https URL)
        content = response.read()
    digest = hashlib.new(algorithm, content).hexdigest()
    if digest != expected_digest:
        msg = f"{url} has the {algorithm} hash {digest}, expected {expected_digest}"
        raise ValueError(msg)
    return content


def write_dataset_file(
    dataset_id: str,
    rows: pd.DataFrame,
    parameter_names: list[str],
    objective: str,
    replicate_counts: pd.Series | None = None,
) -> pathlib.Path:
    """Write ``data/datasets/<dataset_id>.parquet``, as ``data/README.md`` defines it.

    The file has one row for each condition, with the columns ``row_id``, the parameters,
    the objective and ``replicate_count``. The rows are sorted by the parameters, in the
    order of ``parameter_names``. ``row_id`` is the position of the row in this order. The
    results files use it to refer to a row.

    Args:
        dataset_id: The dataset ID. It is also the name of the file.
        rows: One row for each condition, with the parameter columns and the objective column.
        parameter_names: The parameter columns, in the order that sorts the rows.
        objective: The objective column.
        replicate_counts: The number of measurements of each row, in the order of ``rows``.
            None if the source gives one value for each condition only.

    Raises:
        ValueError: If two rows have the same condition, or if an objective value is missing.
    """
    if rows.duplicated(parameter_names).any():
        msg = f"{dataset_id} has a condition two times"
        raise ValueError(msg)
    if rows[objective].isna().any():
        msg = f"{dataset_id} has a missing {objective} value"
        raise ValueError(msg)
    dataset = rows[[*parameter_names, objective]].copy()
    dataset[REPLICATE_COUNT_COLUMN] = (
        replicate_counts.astype("Int64").to_numpy()
        if replicate_counts is not None
        else pd.array([pd.NA] * len(dataset), dtype="Int64")
    )
    dataset = dataset.sort_values(parameter_names).reset_index(drop=True)
    dataset.insert(0, "row_id", pd.RangeIndex(len(dataset)).to_numpy(dtype="int64"))
    path = DATASETS_DIR / f"{dataset_id}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(path, index=False)
    print(f"Written {len(dataset)} rows to {path}")
    return path
