# Data

The datasets are public and are not stored in this repository. Download them from the sources below and place them in this layout, relative to the repository root:

```text
data/external/
|-- S2648/
|   |-- S2648.txt
|   |-- S350.txt
|   `-- pdb/                       # <PDB ID>.pdb, structures of S2648 (S350 is a subset)
|-- S669/
|   |-- S669.txt
|   `-- pdb/                       # <PDB ID>.pdb, structures of S669 and S461
|-- S461/
|   `-- S461.txt
|-- S96/
|   |-- tables/ddgun-preds/predictions-s96.txt
|   `-- pdb/                       # <PDB ID>.pdb, structures of S96
|-- GeoStab_dTm/
|   |-- download/
|   |   |-- S4346.csv
|   |   `-- S571.csv
|   `-- pdb/                       # PDB entries and AlphaFold models of S4346 and S571
`-- ProteinGym/
    `-- tables/                    # written by the scripts in proteingym/
        |-- <assay>.csv
        |-- <assay>_positions.tsv
        |-- sequences.tsv
        `-- structures/<protein>.pdb
```

| Dataset | Task | Source |
| --- | --- | --- |
| S2648, S350 | stability: training set and seen-protein test | `S2648/` folder of the [SheafLapNet repository](https://github.com/yren24/SheafLapNet) |
| S669 | stability: new-protein test | Pancotti et al., Briefings in Bioinformatics 23, bbab555 (2022) |
| S461 | stability: new-protein test | [KORPM repository](https://github.com/chaconlab/korpm) |
| S96 | stability: new-protein test | DDGun supplementary data (Nucleic Acids Research 2022, doi:10.1093/nar/gkac325) |
| S4346, S571 | melting temperature: training and test sets | `data/dTm/` of the [GeoStab repository](https://github.com/Gonglab-THU/GeoStab) |
| 12 assays | fitness | [ProteinGym](https://github.com/OATML-Markslab/ProteinGym) v1.3 |

`S2648.txt`, `S350.txt`, and `S669.txt` are comma-separated, one mutation per line: PDB ID, partner chains, chain, wild-type residue, residue number, mutant residue, pH, and ΔΔG (kcal/mol).

## ProteinGym Assays

Unzip ProteinGym's substitution assays, its cross-validation folds of single substitutions, and its AlphaFold structures into one folder (as `DMS_ProteinGym_substitutions/`, `cv_folds_singles_substitutions/`, and `ProteinGym_AF2_structures/`), then convert them into the tables MutAgent reads:

```bash
python proteingym/pg_subset.py --download-dir <ProteinGym folder> --out-dir data/external/ProteinGym/subset
python proteingym/pg_numbering.py --subset-dir data/external/ProteinGym/subset
python proteingym/pg_to_table.py --subset-dir data/external/ProteinGym/subset --out-dir data/external/ProteinGym/tables
```

## Structures

Each structure folder holds one file per PDB entry, named `<PDB ID>.pdb` in capitals. The melting-temperature run downloads missing structures from RCSB and the AlphaFold database; the stability and fitness runs expect them in place.
