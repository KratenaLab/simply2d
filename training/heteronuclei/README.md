# Heteronucleus models (SI S2.6, S7.5, Table S2.5)

One small GraphGPS trunk per nucleus (256 hidden, 5 layers), initialised from the 13C model of the same size and fully
fine-tuned on that nucleus alone; the same architecture from random weights is the control.

| step | script | notes |
|---|---|---|
| held-out lists | `heldout_split.py <split.json> <heldout_split.json>` | val / test molecules of the fixed per-nucleus split, SI S2.6 (data/heteronuclei/splits/*_heldout_split.json) |
| NMRNet++ membership | `nmrnetpp_keys.py ShiftDB-Lit/<X> nmrnetpp_keys_<X>.csv` | data/heteronuclei/splits/nmrnetpp_keys_{F,P,B,Si}.csv |
| store | `build_het_store.py --z <Z> --records <cleaned corpus> [--split <heldout_split.json>] --npp_keys ... --holdout nmrshiftdb2_split.csv --store <dir> [--extra_labels f19_extra_labels.csv]`, then `simply2d/build_pe_sidecar.py --store <dir> --procs 4` | 19F: --split f19, --extra_labels; 31P: no --split (hash split); 11B / 29Si: --split b11 / si29 |
| 13C trunk | `training/train_c13_gps_het.py` with configs/c13_trunk_gps256.json | the transfer source |
| probe | `train_het.py --config configs/<n>_probe.json --store ... --trunk <c13 256/5> --out <n>_probe` | frozen trunk, head only |
| released model | `train_het.py --config configs/<n>_finetune.json --store ... --trunk <c13 256/5> --head_init <n>_probe.pt --out <n>_finetune` | trunk lr 1e-4 (500-step warm-up), head 3e-4, wd 1e-4, <= 100 epochs, patience 20 |
| scratch control | `train_het.py --config configs/<n>_scratch.json --store ... --trunk <c13 256/5> --out <n>_scratch` | random trunk of the same dims, lr 3e-4 |
| external sets | `predict_het_store.py --ckpt <n>_finetune.pt --store <store> --out preds.csv` | e.g. the recent compounds of Table S7.7 |

Store build for the four released models (z, records, split):

| nucleus | --z | --records | --split | --npp_keys | extra |
|---|---|---|---|---|---|
| 19F | 9 | f19_records_cleaned.csv | f19_heldout_split.json | nmrnetpp_keys_F.csv | --extra_labels f19_extra_labels.csv |
| 31P | 15 | p31_records_final.csv | (hash split) | nmrnetpp_keys_P.csv | |
| 11B | 5 | b11_records_final.csv | b11_heldout_split.json | nmrnetpp_keys_B.csv | |
| 29Si | 14 | si29_records_final.csv | si29_heldout_split.json | nmrnetpp_keys_Si.csv | |

Training on a GPU is not bit-reproducible; the released checkpoints and their predictions
(data/heteronuclei/predictions/<nucleus>/{ours,scratch}.csv) are the runs that were scored.
