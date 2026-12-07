#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "pyarrow"]
# ///
"""Build ``data/datasets/perera_suzuki.parquet``, the Perera Suzuki-Miyaura screen.

- Source: Perera et al., "A platform for automated nanomole-scale reaction screening and
  micromole-scale synthesis in flow", Science 2018 (doi 10.1126/science.aap9112).
- File: ``experiments/data/suzuki/experiment_index.csv`` of github.com/b-shields/edbo
  (Shields et al.), at a fixed commit.
- License: MIT.

The script keeps the rows as the source publishes them, with one value for each condition.

Run it from the repository root: ``uv run preprocessing/build_perera_suzuki.py``.
"""

import io

import pandas as pd
from _dataset_file import download_checked, write_dataset_file

SOURCE_URL = (
    "https://raw.githubusercontent.com/b-shields/edbo/"
    "9b41eac3f6d9e520547702fd5b0c7ef6441625a4/experiments/data/suzuki/experiment_index.csv"
)
SOURCE_SHA256 = "cc1abd59e4f5f8f87721155bbdde7c6dcf95ff14d66484ca9e71c17c001c9768"
PARAMETER_NAMES = [
    "Electrophile_SMILES",
    "Nucleophile_SMILES",
    "Ligand_SMILES",
    "Base_SMILES",
    "Solvent_SMILES",
]
OBJECTIVE = "yield"


def main() -> None:
    rows = pd.read_csv(io.BytesIO(download_checked(SOURCE_URL, SOURCE_SHA256)))
    write_dataset_file("perera_suzuki", rows, PARAMETER_NAMES, OBJECTIVE)


if __name__ == "__main__":
    main()
