#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "pyarrow"]
# ///
"""Build ``data/datasets/minot_ir_borylation.parquet``, the Ir C-H borylation screen.

- Source: Minot, Stenzhorn et al., "Advancing chemical reaction prediction in data-scarce
  drug discovery with active and geometric deep learning", Nat. Comput. Sci. 2026
  (doi 10.1038/s43588-026-01063-0).
- Files: the three active-learning rounds of the Zenodo record 10.5281/zenodo.20773622.
  The script checks each file with the md5 hash that Zenodo publishes.
- License: CC-BY-4.0.

Each substrate was run on one 96-well plate: 12 ligands × 8 solvents. The dataset file has
one row for each substrate, ligand and solvent that the source gives: 4,725 rows for 50
substrates. 44 plates are full (96 rows). Six plates are not full, because the source has
no well for some ligand and solvent pairs: these plates have 95, 94, 94, 94, 90 and 34 rows.

- The objective is the LC-MS conversion to mono-borylated products, summed over the sites,
  as a percentage.
- One substrate was run two times. Its row holds the median of its wells, and
  ``replicate_count`` holds the number of these wells.

Run it from the repository root: ``uv run preprocessing/build_minot_ir_borylation.py``.
"""

import io

import pandas as pd
from _dataset_file import download_checked, write_dataset_file

RECORD_URL = "https://zenodo.org/api/records/20773622/files"
MD5_BY_FILE = {
    "Minot_AL1_Data.csv": "4f7d2d265ac5b5c7c1ffe46a27ec20e0",
    "Minot_AL2_Data.csv": "7de21d6809d4039a11bd19477bb44df8",
    "Minot_AL3_Data.csv": "8a0eed2ea6a8defd57e78f5b4ba9a70f",
}
# The condition columns of the source, and their names in the dataset file.
PARAMETER_NAME_BY_SOURCE_COLUMN = {
    "startingmat_1_smiles": "Substrate SMILES",
    "ligand_1_smiles": "Ligand SMILES",
    "solvent_1_smiles": "Solvent SMILES",
}
CONVERSION_COLUMN = "sum_mono_bo_conv"
OBJECTIVE = "Conversion %"


def download_round(file_name: str) -> pd.DataFrame:
    """Return the wells of one active-learning round."""
    content = download_checked(f"{RECORD_URL}/{file_name}/content", MD5_BY_FILE[file_name], algorithm="md5")
    return pd.read_csv(io.BytesIO(content), sep="\t", low_memory=False)


def main() -> None:
    wells = pd.concat([download_round(file_name) for file_name in MD5_BY_FILE], ignore_index=True)
    # groupby drops a row with a missing key without an error. Thus stop if a well has no SMILES.
    if wells[list(PARAMETER_NAME_BY_SOURCE_COLUMN)].isna().any(axis=None):
        msg = "a well of the source has no substrate, ligand or solvent SMILES"
        raise ValueError(msg)
    conditions = (
        wells.groupby(list(PARAMETER_NAME_BY_SOURCE_COLUMN))[CONVERSION_COLUMN]
        # "count" counts only the wells with a value. The median also uses only these wells.
        .agg(["median", "count"])
        .reset_index()
        .rename(columns=PARAMETER_NAME_BY_SOURCE_COLUMN)
    )
    # The source gives a fraction. Round the percentage to 2 decimals, to remove float noise.
    conditions[OBJECTIVE] = (conditions["median"] * 100).round(2)
    write_dataset_file(
        "minot_ir_borylation",
        conditions,
        list(PARAMETER_NAME_BY_SOURCE_COLUMN.values()),
        OBJECTIVE,
        conditions["count"],
    )


if __name__ == "__main__":
    main()
