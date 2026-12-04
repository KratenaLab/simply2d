# Heteronucleus benchmarks (SI S7.5, Tables S7.5-S7.7, Fig. 5B)

| table / figure | script | input |
|---|---|---|
| Table S7.5, Fig. 5B data, novelty strata, 31P classes, Table S7.6, other held-out folds | `test_fold.py --preds data/heteronuclei/predictions --out het_test_fold.md [--p31_records <31P corpus>]` | one prediction csv per model and nucleus |
| lookup baseline | `lookup.py --store <store> --z <Z> --out lookup.csv` | the training store (train fold) |
| 19F against NMRNet++'s own labels | `nmrnetpp_labels.py --z 9 --npp_valid ShiftDB-Lit/F/valid.lmdb --store <19F store> --preds ours=... --published 2.28` | |
| Table S7.7 (compounds published after every training corpus) | `recent.py records / qc / score` | data/heteronuclei/recent/<nucleus>_set.csv and predictions |

Prediction files: csv with smiles, rank, fold, y, pred (environment = canonical rank of the nucleus in the store's
SMILES, prediction = mean over symmetry-equivalent atoms). Our models: training/heteronuclei/train_het.py and
predict_het_store.py. Competitors (competitors/): `nmrnetpp_het_train.py` (NMRNet++ retrained with its recipe minus our
held-out molecules) and `predict_nmrnetpp_het.py`, `nmrnet_all_score.py` (NMRNet, released All weights),
`lefshift_score.py` (lefshift fds-1000). Conformers for the Uni-Mol models: benchmarks/competitors/nmrnetpp/
nmrnetpp_conformers.py (mmff mode). SDGNN (31P) was retrained on our split with an own PyTorch implementation of the
published architecture; its predictions ship as predictions/31P/sdgnn.csv (released checkpoint: sdgnn_released.csv).

Table S7.7 run, per nucleus:

    python recent.py records --nuc 19F --set 19F_set.csv --out records_19F.csv
    python training/heteronuclei/build_het_store.py --z 9 --records records_19F.csv --npp_keys nmrnetpp_keys_F.csv \
        --holdout nmrshiftdb2_split.csv --store store_recent_19F
    python simply2d/build_pe_sidecar.py --store store_recent_19F --procs 4
    python training/heteronuclei/predict_het_store.py --ckpt f19_finetune.pt --store store_recent_19F --out 19F/ours.csv
    python recent.py qc --nuc 19F --set 19F_set.csv --windows f19_windows.json --out qc_19F.csv
    python recent.py score --nuc 19F --set 19F_set.csv --qc qc_19F.csv --ref ours \
        --preds ours=19F/ours.csv scratch=19F/scratch.csv nmrnetpp=19F/nmrnetpp.csv nmrnet_all=19F/nmrnet_all.csv

(31P / 11B: `qc --corpus` with the cleaned 31P / 11B corpus instead of `--windows`.)
