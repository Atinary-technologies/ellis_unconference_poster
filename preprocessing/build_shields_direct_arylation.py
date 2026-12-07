#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "pyarrow"]
# ///
"""Build ``data/datasets/shields_direct_arylation.parquet``, the direct arylation screen.

- Source: Shields et al., "Bayesian reaction optimization as a tool for chemical
  synthesis", Nature 2021, 590, 89 (doi 10.1038/s41586-021-03213-y).
- Files: ``experiments/data/direct_arylation/experiment_index.csv`` of
  github.com/b-shields/edbo, and the ligand, base and solvent lists of the same folder, at
  a fixed commit. The script checks the hash of each file.
- License: MIT.

The screen is a Pd-catalysed direct arylation: 12 ligands, 4 bases, 4 solvents, 3
concentrations and 3 temperatures. The script keeps all rows of the index. It changes the
name ``Temp_C`` to ``Temperature``, and it gives each ligand, base and solvent the name
from its list.

Run it from the repository root: ``uv run preprocessing/build_shields_direct_arylation.py``.
"""

import io

import pandas as pd
from _dataset_file import download_checked, write_dataset_file

SOURCE_URL_PREFIX = (
    "https://raw.githubusercontent.com/b-shields/edbo/"
    "9b41eac3f6d9e520547702fd5b0c7ef6441625a4/experiments/data/direct_arylation/"
)
SOURCE_SHA256_BY_FILE = {
    "experiment_index.csv": "2e07b31fdc537098feb11cbf53dacdbaeffcb946b565144d77edaeb8d97bddfd",
    "ligand-list.csv": "ba82fa46bc6bd4057c47d4912b9d17ca55f03f9a3e29874137da27e10b7be6b0",
    "base-list.csv": "ade0201d62915b01898a57a5bca5450b3b43ebc640edebdf492d36ea3ed21835",
    "solvent-list.csv": "8b3220b20c33b47550cb56553db710553eed9a15eabafc23a83ecafc99b3e03e",
}
COMPONENTS = ["Ligand", "Base", "Solvent"]
PARAMETER_NAMES = [*COMPONENTS, "Concentration", "Temperature"]
OBJECTIVE = "yield"


def read_source(name: str) -> pd.DataFrame:
    """Return one of the source files, after a check of its hash."""
    content = download_checked(SOURCE_URL_PREFIX + name, SOURCE_SHA256_BY_FILE[name])
    return pd.read_csv(io.BytesIO(content))


def main() -> None:
    rows = read_source("experiment_index.csv").rename(columns={"Temp_C": "Temperature"})
    for component in COMPONENTS:
        smiles_column = f"{component}_SMILES"
        component_list = read_source(f"{component.lower()}-list.csv")
        if component_list[smiles_column].duplicated().any():
            msg = f"The {component.lower()} list names a SMILES twice"
            raise ValueError(msg)
        name_by_smiles = component_list.set_index(smiles_column)[component]
        rows[component] = rows[smiles_column].map(name_by_smiles)
        if rows[component].isna().any():
            msg = f"The {component.lower()} list does not name every {component.lower()}"
            raise ValueError(msg)
    write_dataset_file("shields_direct_arylation", rows, PARAMETER_NAMES, OBJECTIVE)


if __name__ == "__main__":
    main()
