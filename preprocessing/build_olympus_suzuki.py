#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "pyarrow"]
# ///
"""Build ``data/datasets/olympus_suzuki.parquet``, the Olympus Suzuki yield dataset.

- Source: Häse et al., "Olympus: a benchmarking framework for noisy optimization and
  experiment planning", Mach. Learn.: Sci. Technol. 2021 (doi 10.1088/2632-2153/abedc8).
- File: the folder ``dataset_suzuki`` of the ``olymp`` 0.0.1b0 wheel.
- License: MIT.

Run it from the repository root: ``uv run preprocessing/build_olympus_suzuki.py``.
"""

from _dataset_file import write_dataset_file
from _olympus import read_olympus_dataset

PARAMETER_NAMES = ["temperature", "pd_mol", "arbpin", "k3po4"]
OBJECTIVE = "yield"


def main() -> None:
    rows, replicate_counts = read_olympus_dataset(
        olympus_dataset_name="dataset_suzuki",
        sha256="88e3c2613ee6238300f3b326c34d14dc3f76f0335a3e193cf423750146c819b6",
        column_names=(*PARAMETER_NAMES, OBJECTIVE),
    )
    write_dataset_file("olympus_suzuki", rows, PARAMETER_NAMES, OBJECTIVE, replicate_counts)


if __name__ == "__main__":
    main()
