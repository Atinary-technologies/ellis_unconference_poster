#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "pyarrow"]
# ///
"""Build ``data/datasets/dreher_doyle.parquet``, the Buchwald-Hartwig amination screen.

- Source: Ahneman, Estrada, Lin, Dreher and Doyle, "Predicting reaction performance in
  C-N cross-coupling using machine learning", Science 2018 (doi 10.1126/science.aar5169).
- File: ``gauche/datasets/reactions/DreherDoyle.csv`` of github.com/leojklarner/gauche, at
  a fixed commit. The script checks the hash of the file.
- License: MIT.

The screen has 15 aryl halides, 4 ligands, 3 bases and 22 additives. GAUCHE gives 3,955 of
the 3,960 combinations, with one value for each condition. The script keeps these rows as
GAUCHE publishes them. It removes the ``rxn`` column, the reaction SMILES, because the four
parameters give the same information.

Run it from the repository root: ``uv run preprocessing/build_dreher_doyle.py``.
"""

import io

import pandas as pd
from _dataset_file import download_checked, write_dataset_file

SOURCE_URL = (
    "https://raw.githubusercontent.com/leojklarner/gauche/"
    "3380401387873e826a81454ab22ab452dca41ae9/gauche/datasets/reactions/DreherDoyle.csv"
)
SOURCE_SHA256 = "a41de4a1d2f31048ebf37e5dd9a8b11afa30dd86598c44d1fd66752066e4a75a"
PARAMETER_NAMES = ["ligand", "additive", "base", "aryl halide"]
OBJECTIVE = "yield"


def main() -> None:
    content = download_checked(SOURCE_URL, SOURCE_SHA256)
    rows = pd.read_csv(io.BytesIO(content))
    write_dataset_file("dreher_doyle", rows, PARAMETER_NAMES, OBJECTIVE)


if __name__ == "__main__":
    main()
