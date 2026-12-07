#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "pyarrow"]
# ///
"""Build ``data/datasets/ni_suzuki_monophosphines.parquet``, the Ni Suzuki ligand screen.

- Source: Newman-Stonebraker et al., "Univariate classification of phosphine ligation
  state and reactivity in cross-coupling catalysis", Science 2021
  (doi 10.1126/science.abj4213).
- File: ``Vbur/rxns/smiles.csv`` of github.com/doyle-lab-ucla/ochem-data, at a fixed commit.
- License: CC-BY-4.0.

The script keeps the rows as the source publishes them, with one value for each condition.
Each of the five boronic acids was screened with one aryl chloride only. Thus the 450 rows
are all pairs of a boronic acid and one of the 90 ligands.

The boronic acid sets the chloride, so ``chloride_smiles`` adds no information. The file
keeps it, because the runs used it: D, the number of parameters, is 3 and not 2. D sets the
size of the initial design. ``data/README.md`` explains this.

Run it from the repository root: ``uv run preprocessing/build_ni_suzuki_monophosphines.py``.
"""

import io

import pandas as pd
from _dataset_file import download_checked, write_dataset_file

SOURCE_URL = (
    "https://raw.githubusercontent.com/doyle-lab-ucla/ochem-data/"
    "e739f4d4d2002218fd225de5e8b2e6c235cabd6b/Vbur/rxns/smiles.csv"
)
SOURCE_SHA256 = "72324124712965df399ddb0e6a375e5cfd692f497c02e5289d02f05e832b9ec5"
PARAMETER_NAMES = ["chloride_smiles", "boronic_acid_smiles", "ligand_smiles"]
OBJECTIVE = "yield"


def main() -> None:
    content = download_checked(SOURCE_URL, SOURCE_SHA256)
    # The ochem-data file starts with a byte order mark. The utf-8-sig encoding removes it.
    rows = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
    write_dataset_file("ni_suzuki_monophosphines", rows, PARAMETER_NAMES, OBJECTIVE)


if __name__ == "__main__":
    main()
