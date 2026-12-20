# Conformer-based ML predictors on the Figure 6 proposals (SI S8.5.1, Tables S8.23-S8.24)

CSP5, NMRNet and DP5q on every structure of Figure 6, scored with the same scripts and pairing as Simply2D
(`../cases_assigned.py`, `../cases.py`, `../common.py`).

```bash
export SIMPLY2D_DATA=/path/to/data      # the data folder of the data record
# predictions, each in the competitor's own environment (see benchmarks/competitors/README.md)
python run_csp5_cases.py                # -> csp5_general.json, csp5_solvent.json, csp5_timing.json
DP5_CODE=/path/to/DP5 python run_dp5q_cases.py   # -> dp5q.json, dp5q_quantiles.npz, dp5q_timing.json
#   NMRNet: benchmarks/competitors/nmrnet/run_nmrnet.py on the SMILES of data/revisions/cases.csv -> nmrnet.json
# scoring
python score_models.py csp5_solvent csp5_general.json csp5_solvent.json "C6D6,DMSO-d6"
python score_models.py nmrnet nmrnet.json
python score_models.py dp5q dp5q.json
python dp5_probs.py                     # DP5 probability of the proposed vs the published structure
python make_results.py                  # -> results.md
```

All files are read from and written to the working folder. Passing the cached Simply2D predictions through
`score_models.py` reproduces Table S8.1 and the per-carbon values of S8.2 exactly.
