# Competitor runners

Every competitor was run by us from its released code and weights, with its published protocol (SI S6.1, Table S6.1).
This folder holds only our runners; the models themselves are obtained from their authors. Each runner writes raw
predictions keyed by SMILES; `../collect_predictions.py` maps them onto the benchmark atoms (format names below), and
`../ol500.py`, `../np400.py`, `../ol500_h1.py` score them.

| model | source (version) | runner | output format |
|---|---|---|---|
| CSP5 | PyPI `csp5` 0.2.18 | `csp5/run_csp5.py` (`--nucleus 13C` or `1H`) | json |
| NMRNet | github Colin-Jay/NMRNet, released weights | `nmrnet/run_nmrnet.py` (5 folds x 5 conformers; 13C and 1H) | json |
| NMRNet++ | github YongqiJin/NMRNetplusplus @ 3ba8b9c, Zenodo 18232165 | `nmrnetpp/nmrnetpp_conformers.py` -> `nmrnetpp_seen.py` -> `run_nmrnetpp.py bench` -> `../convert_preds.py nmrnetpp` (folds that never saw a molecule) | json |
| CASCADE-2.0 | github asbhd/CASCADE-2.0 @ d97042e | `cascade2/run_cascade2.py` (Predict_SMILES_FF_GPR and Predict_SMILES_FF) | json |
| respredict | github stefhk3/nmr-respredict-docker @ 5642574 | `respredict/run_respredict.py` | json |
| SGNN 2022 | published checkpoint (AstraZeneca nmr_sgnn, Apache-2.0) | `training/r0_sgnn_predict.py` (the same predictions start the assignment loop) -> `../convert_preds.py sgnn` | json |
| TL-AFE | github zarkoivkovicc/TL-AFE-13C-NMR @ e61f0f1 | `tlafe/run_tlafe.py` | json |
| MagNET | github ekwan/MagNET @ 2603923, weights ekwan16/MagNET, aimnet 0.2.5 | `magnet/run_magnet.py inputs / geom / predict --nucleus 13C|1H` | keyed |
| CASCADE 1.0 | github patonlab/CASCADE | `cascade1/run_cascade1.py` (model code `cascade1/cascade_model.py`) -> `../convert_preds.py cascade` | json; 1H from the jsonl |
| DP5q | github ruslankotl/DP5 @ b79968c | `dp5q/run_dp5q.py confs`, then `predict` | json |
| PRISM (mol2spec) | github alhqlearn/PRISM @ 8a00fa9, Zenodo checkpoints | `prism/run_prism.py` | prism (peak list) |
| nmrshiftdb2 HOSE | nmrshiftdb2 predictorc.jar / predictorh.jar, CDK 2.5 | `hose/run_hose.py` (`--h1` for 1H) | json |

`capped_map.py` runs a function over many molecules with a hard per-molecule time cap (used by the NMRNet++ conformer
step and by the speed comparison).

Reproducibility: rerunning a runner on benchmark molecules gives the released predictions exactly, with two
exceptions that lie in the models' own protocols: TL-AFE embeds its 1,000 conformers without a random seed (compound
MAE varies by up to 0.06 ppm between runs), and MagNET's batched inference varies by up to 0.015 ppm per carbon. The
released prediction files in the data record are the runs that were scored.
