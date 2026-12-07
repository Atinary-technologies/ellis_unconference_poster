"""Read an Olympus dataset from the ``olymp`` 0.0.1b0 wheel.

The ``data.csv`` file of a dataset in the wheel has no header. Thus this module reads the
column names from the ``config.json`` file next to it, and compares them with the names
that the build script expects.

If the source measured a condition more than one time, the condition becomes one row. The
row holds the median of the measurements, and its replicate count is their number.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import statistics
import zipfile

import pandas as pd
from _dataset_file import download_checked

OLYMP_WHEEL_URL = (
    "https://files.pythonhosted.org/packages/4b/ee/"
    "f4115f12f14cad055e8ce97e8c9fd983212da70a6d3ad0fc42abf8349cad/"
    "olymp-0.0.1b0-py3-none-any.whl"
)
OLYMP_WHEEL_SHA256 = "d9aed9fd153c17631e343ea4f0524066398baae0ae1fe208b0d8f456d66142b4"

# The BO runs found the dataset row of a proposed condition with a tolerance of 1e-6. If two
# conditions are closer than two times this tolerance, one proposal can match the two rows.
MIN_CONDITION_GAP = 2e-6


def read_olympus_dataset(
    olympus_dataset_name: str, sha256: str, column_names: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.Series]:
    """Return one row for each condition of an Olympus dataset, and the replicate count of each row.

    Args:
        olympus_dataset_name: The folder of the dataset in the wheel, for example ``dataset_suzuki``.
        sha256: The sha256 hash of the ``data.csv`` file of that folder.
        column_names: The column names that ``config.json`` gives: the parameters, then the
            objective. The dataset file uses the same names.

    Raises:
        ValueError: If a hash or the column names are not the expected ones, if a row has
            too few or too many values, or if two conditions are too near (see
            ``MIN_CONDITION_GAP``).
    """
    wheel_content = download_checked(OLYMP_WHEEL_URL, OLYMP_WHEEL_SHA256)
    folder = f"olympus/datasets/{olympus_dataset_name}"
    with zipfile.ZipFile(io.BytesIO(wheel_content)) as wheel:
        content = wheel.read(f"{folder}/data.csv")
        config = json.loads(wheel.read(f"{folder}/config.json"))
    digest = hashlib.sha256(content).hexdigest()
    if digest != sha256:
        msg = f"{folder}/data.csv has sha256 {digest}, expected {sha256}"
        raise ValueError(msg)
    source_names = tuple(column["name"] for column in config["parameters"] + config["measurements"])
    if source_names != column_names:
        msg = f"{folder} has the columns {source_names}, expected {column_names}"
        raise ValueError(msg)

    rows = [[float(value) for value in row] for row in csv.reader(io.StringIO(content.decode())) if row]
    if any(len(row) != len(column_names) for row in rows):
        msg = f"{olympus_dataset_name} has a row with too few or too many values"
        raise ValueError(msg)

    outcomes_by_condition: dict[tuple[float, ...], list[float]] = {}
    for row in rows:
        outcomes_by_condition.setdefault(tuple(row[:-1]), []).append(row[-1])
    _check_conditions_apart(list(outcomes_by_condition), olympus_dataset_name)
    medians = [[*condition, statistics.median(outcomes)] for condition, outcomes in outcomes_by_condition.items()]
    replicate_counts = pd.Series([len(outcomes) for outcomes in outcomes_by_condition.values()], dtype="int64")
    return pd.DataFrame(medians, columns=list(column_names), dtype="float64"), replicate_counts


def _check_conditions_apart(conditions: list[tuple[float, ...]], dataset_name: str) -> None:
    """Raise ValueError if two conditions are nearer than ``MIN_CONDITION_GAP`` on all parameters."""
    for index, left in enumerate(conditions):
        for right in conditions[index + 1 :]:
            gap = max(abs(a - b) for a, b in zip(left, right, strict=True))
            if gap < MIN_CONDITION_GAP:
                msg = f"{dataset_name} has two conditions only {gap} apart"
                raise ValueError(msg)
