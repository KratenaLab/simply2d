# Simply2D

Code of the paper *Simply2D* (2D graph models for 13C, 1H, 19F, 31P, 11B and 29Si NMR shift prediction, trained on
NMRexp-C, a curated version of the NMRexp corpus). The data record (corpora, patch lists, benchmark sets, per-compound
predictions of every model, checkpoints) is archived at TU Wien Research Data, [doi:10.48436/3grjr-bv496](https://doi.org/10.48436/3grjr-bv496); paths below refer to its folders
as `data/...` and `models/...`.

## Layout

| folder | contents | SI |
|---|---|---|
| `simply2d/` | featurisation (RDKit, `rdkit_cip_dump*.py`), store builder, GraphGPS / PAGTN networks, `predict.py` | S4.1-S4.3 |
| `training/` | round-0 labels (SGNN 2022), assignment and confidence gate, relabelling, 13C trainer, one config per run (`configs/c13`), `run_chain.sh`, `run_ablations.sh`; `h1/`, `heteronuclei/`; gate statistics (`stats/`) | S4, S5, S7 |
| `curation/` | NMRexp -> NMRexp-C: extraction (`extract_13c.py`), stage-1 rules (`filter_13c.py`), detectors, SI reading, rule classes, reader briefs and tools, patch-list application (`apply_patches.py`), statistics; `h1/`, `heteronuclei/` | S1, S2 |
| `benchmarks/` | scorer (`score.py`), OL500, NP400, OL500-1H, overlap check, set builds, competitor runners, heteronuclei, structure revisions, epimers, timing | S3, S6-S9 |
| `paper/tables/` | SI tables computed from the benchmark outputs (ablations, coverage, halogen and isocyanide carbons, NP400 classes, OL500 composition) | S3, S5, S6 |

Every number in the SI that a script produces is cited there as `[folder\file.py]`.

## Data and models

Download the archives of the data record ([doi:10.48436/3grjr-bv496](https://doi.org/10.48436/3grjr-bv496)) and unpack them into the repository root:
`simply2d_data.zip` gives `data/`, the four `simply2d_models_*.zip` give `models/`. `SHA256SUMS.txt` in the record lists
the checksum of every archive and every unpacked file.

## Install

    conda env create -f environment.yml && conda activate simply2d

## Predict

    python simply2d/predict.py models/simply2d_13c_round2.pt molecules.csv out.json [--device cuda]

`molecules.csv`: columns `smiles`, `solvent` (as reported, e.g. CDCl3; empty = unknown). Output:
`{smiles: {"13C": {atom index: ppm}}}` in RDKit atom order (1H checkpoints add `"1H"`). The released models are
`models/simply2d_13c_round2.pt` (13C) and `models/h1_dedicated_r2.pt` (Simply2D-1H); every checkpoint is named after its
training config (`training/configs/c13`, `training/h1/configs`, `training/heteronuclei/configs`).

## Reproduce

| step | command |
|---|---|
| NMRexp-C from the public NMRexp file (Zenodo 10.5281/zenodo.17296666) | `curation/extract_13c.py` -> `curation/filter_13c.py --exclude data/nmrexp-c/stage1_excluded_13c.csv` -> `curation/apply_patches.py --corpus published` (`--corpus training` gives the corpus the models were trained on) |
| curation tables S1.1, S1.3, S1.4, S1.6, review tally | `curation/stats/outcomes.py`, `detector_table.py`, `causes.py`, `review.py` |
| 13C models (rounds 0-2) | `training/run_chain.sh` |
| ablations and data scaling | `training/run_ablations.sh` |
| 13C benchmarks (Tables S6.2, S3.4, ...) | `benchmarks/ol500.py`, `benchmarks/np400.py` on `data/benchmarks` + `data/predictions`, then `paper/tables/*.py` |
| 1H | `curation/h1/extract_1h.py` -> `curation/h1/apply_patches_1h.py` (curation steps in `curation/h1/`), `training/h1/run_h1.sh`, `benchmarks/ol500_h1.py` |
| heteronuclei | `curation/heteronuclei/README.md`, `training/heteronuclei/README.md`, `benchmarks/heteronuclei/` |
| structure revisions (Fig. 6, S8) | `benchmarks/revisions/*.py` (`cases.py`: the MAE under each structure of Fig. 6) |
| independent checks of Fig. 6 (S8.5) | `benchmarks/revisions/ml3d/` (CSP5, NMRNet, DP5q), `benchmarks/revisions/dft/` (DFT at the DP4+ level, DP4+) |

GPU training is not bit-reproducible (nondeterministic kernels); the released checkpoints are the models of the paper,
and every benchmark number is computed from their saved predictions.

## Licence

The code in this repository is under the MIT licence (`LICENSE`). The data record released with the paper
([doi:10.48436/3grjr-bv496](https://doi.org/10.48436/3grjr-bv496): NMRexp-C and the patch lists, benchmark sets, predictions and model weights) is under the Creative Commons
Attribution 4.0 International licence (CC BY 4.0). Upstream sources keep their own terms and are credited: NMRexp (CC BY 4.0,
Zenodo 10.5281/zenodo.17296666), from which NMRexp-C is derived, and Ilm-NMR-P31 (Hack et al., J. Cheminf. 2023;
BSD-3-Clause), contained in the 31P corpus. Third-party sets that may not be redistributed ship as keys plus a rebuild
script.
