# DFT check of the Figure 6 proposals (SI S8.5.2, Table S8.25)

Every structure of Figure 6 at the level for which DP4+ was parametrised:

1. relative stereoisomers left open in the published SMILES enumerated (RDKit); each constitution is scored with its
   best-fitting computed stereoisomer
2. conformers: RDKit ETKDGv3 -> MMFF94 prefilter -> GFN2-xTB / ALPB (solvent of the published list), duplicates
   removed, 3 kcal/mol window
3. B3LYP/6-31G(d) (RIJCOSX) optimisation of the 10 lowest conformers in ORCA
4. GIAO mPW1PW91/6-31+G(d,p), CPCM, on the conformers within 3 kcal/mol (at most 6); TMS with the same protocol
5. scoring with the pairing of `cases_assigned.py` (per-carbon MAE with the authors' assignment; assignment-free MAE
   via `common.fit`), 13C DP4+ with the DP4+App parameters of this level (`dp4plus_params.json`)

Requirements: ORCA (6 or later, academic licence), xtb 6.x, Python with RDKit, NumPy, pandas, SciPy.

```bash
export SIMPLY2D_DATA=/path/to/data      # the data folder of the data record (data/revisions/cases.csv, ...)
python dft_pipeline.py --orca /path/to/orca --xtb /path/to/xtb --work runs [--slots 4 --nprocs 8]
DFT_WORK=runs python score_dft.py       # -> dft_results.md / .csv, timings_cores.csv next to runs/
```

`dft_pipeline.py` is resumable: a step whose output ended normally is never rerun. `--slots` ORCA jobs run in parallel
(each with `--nprocs` cores); a job that writes nothing for 90 min is killed and restarted once. Core-hours are read
from each ORCA output (cores from the echoed input, time from "TOTAL RUN TIME").

- `lower_priority.ps1`: Windows helper that keeps ORCA's MPI workers at below-normal priority.

Notes: GOAT (ORCA's conformer search) hung repeatedly with MS-MPI on Windows, which is why the conformer search uses
RDKit and standalone xtb. The DP4+ parameters were fitted on Gaussian calculations; Table S8.25 also gives the
probability from the scaled term alone.
