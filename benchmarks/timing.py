"""Speed (SI S6.6, Tables S6.7 and S6.8): end-to-end timing from SMILES to 13C shifts, and the whole-corpus prediction.

Protocol (Table S6.7): 3,243 molecules (data/benchmarks_build/timing/t3k.csv, columns smiles, solvent), wall clock
including model loading, featurisation, conformer or geometry generation and every format conversion. Each model runs
in a fresh, empty work folder, one model at a time on an otherwise idle machine, with the device and worker settings of
its benchmark runs. Every molecule has a hard cap of 60 s (exported as TIMING_CAP); a capped molecule is charged its
60 s and counts as not predicted. Caps are counted from the runners' own markers ('CAPPED <smiles>' lines, 'TIMEOUT'
in the DP5q conformer log or the CASCADE 1.0 output, 'hang/crash' in the HOSE failure file).

  python timing.py run    <molecules.csv> <work folder> --ckpt <Simply2D checkpoint> [--tools tools.json] [model ...]
         -> <work folder>/timing.tsv (resumable: a model already in the file is skipped)
  python timing.py table  <timing.tsv> <n molecules> [<timing.tsv> <n> ...]   -> Tables S6.7 (x Simply2D GPU) and S6.8
         (the paper's runs: data/benchmarks_build/timing/timing_t3k.tsv 3243, timing_t100.tsv 100)
  python timing.py corpus <corpus records csv> <work folder> --ckpt <Simply2D checkpoint>
         -> whole-corpus prediction, every unique structure (column cansmi) with its most common solvent, stages timed
  python timing.py csp5   <structures.smi> <out.json>   (the capped CSP5 call used by `run`)

tools.json maps the placeholders of the competitor commands below to local paths, e.g. {"PY_CSP5": ".../python.exe",
"CSP5_SRC": ".../csp5-0.2.18/src", "PY_NMRNET": ..., "NMRNET_WEIGHTS": ..., ...}. The competitor commands are the
protocol used for Table S6.7; they are listed here so that the timing can be repeated, the models themselves come from
their authors (competitors/README.md). MagNET: only its AIMNet2 geometry step is timed (a lower bound).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COMP = HERE / "competitors"
CAP = 60
NOGPU = 'CUDA_VISIBLE_DEVICES=""'
CORPUS_N = 1_251_888

SIMPLY = r'''import sys, json, pandas as pd
from pathlib import Path
sys.path.insert(0, r"{ROOT}/simply2d")
from predict import build_store, predict
d = pd.read_csv(r"{CSV}"); w = Path(sys.argv[2])
st = build_store(list(dict.fromkeys(d.smiles)), dict(zip(d.smiles, d.solvent)), w, procs=16)
P = predict(Path(r"{CKPT}"), st, sys.argv[1])
json.dump({{s: {{"13C": {{str(i): float(x) for i, x in enumerate(v["c13"])}}}} for s, v in P.items()}}, open(w / "out.json", "w"))'''

# name: (device, workers, [shell commands, run in the work folder $W])
MODELS = {
    "Simply2D (GPU)": ("GPU", "16 CPU for features", ['"{PY}" -c \'{SIMPLY}\' cuda "$W"']),
    "Simply2D (CPU)": ("CPU", "16", [NOGPU + ' "{PY}" -c \'{SIMPLY}\' cpu "$W"']),
    "SGNN 2022": ("CPU", "8", ['CUDA_VISIBLE_DEVICES=-1 "{PY}" -u "{ROOT}/training/r0_sgnn_predict.py" --records "$W/records.csv" '
                               '--out "$W/sgnn.csv" --procs 8 --ckpt "{SGNN_CKPT}"',
                               '"{PY}" -I "{COMP}/convert_preds.py" sgnn "$W/sgnn.csv" "{SMI}" "$W/out.json" "$W/conv.log"']),
    "PRISM (mol2spec)": ("GPU", "1", ['"{PY}" -u "{COMP}/prism/run_prism.py" "{SMI}" "$W/prism.csv" --repo "{PRISM_REPO}" '
                                      '--checkpoints "{PRISM_CKPT}" --python "{PY_PRISM}"']),
    "NMRNet++": ("CPU", "6 conformer workers", ['"{PY}" -u "{COMP}/nmrnetpp/nmrnetpp_conformers.py" "$W/anchors.csv" "$W/conf.pkl" 6 etkdg',
                                               NOGPU + ' "{PY}" -u "{COMP}/nmrnetpp/run_nmrnetpp.py" bench "{NPP_RUN}" "{NPP_DATA}" "$W/conf.pkl" '
                                               '"{NPP_SEEN}" timing "$W/raw.json"',
                                               '"{PY}" -I "{COMP}/convert_preds.py" nmrnetpp "$W/raw.json" "{SMI}" "$W/out.json" "$W/conv.log" "$W/conf.pkl"']),
    "respredict": ("CPU", "1", ['"{PY_RESPREDICT}" -u "{COMP}/respredict/run_respredict.py" "{RESPREDICT_REPO}" "{SMI}" "$W/out.json"']),
    "CASCADE-2.0": ("CPU", "1", ['"{PY_CASCADE2}" -u "{COMP}/cascade2/run_cascade2.py" "{CASCADE2_REPO}/models/Predict_SMILES_FF_GPR" '
                                '"{CASCADE2_REPO}/models/Predict_SMILES_FF_GPR/best_model_val_mae.h5" "{SMI}" "$W/out.json" --chunk 40 --cap {CAP}']),
    "DP5q": ("CPU", "6", [NOGPU + ' "{PY_DP5Q}" -I "{COMP}/dp5q/run_dp5q.py" confs "{SMI}" "$W" --workers 6 --cap {CAP} --repo "{DP5_REPO}"',
                          NOGPU + ' "{PY_DP5Q}" -I "{COMP}/dp5q/run_dp5q.py" predict "{SMI}" "$W" "$W/out.json" --repo "{DP5_REPO}"']),
    "CSP5": ("CPU", "1", ['PYTHONPATH="{CSP5_SRC}" "{PY}" -W ignore -u "{HERE}/timing.py" csp5 "{SMI}" "$W/out.json"']),
    "nmrshiftdb2 HOSE": ("CPU, Java", "4 threads", ['"{PY}" -I "{COMP}/hose/run_hose.py" "{SMI}" "$W" "$W/out.json" --hose-dir "{HOSE_DIR}" '
                                                   '--chunk 25 --timeout {CAP}']),
    "CASCADE 1.0": ("CPU", "6", ['"{PY_CASCADE1}" -I "{COMP}/cascade1/run_cascade1.py" "{SMI}" "$W/raw.json" --models "{CASCADE1_MODELS}" '
                                '--workers 6 --cap {CAP}',
                                '"{PY}" -I "{COMP}/convert_preds.py" cascade "$W/raw.jsonl" "{SMI}" "$W/out.json" "$W/conv.log"']),
    "NMRNet": ("CPU", "5 folds x 5 conformers", ['"{PY_NMRNET}" -I "{COMP}/nmrnet/run_nmrnet.py" "{NMRNET_WEIGHTS}" "{SMI}" "$W/out.json" 5']),
    "MagNET": ("CPU, geometry only", "6", ['"{PY_MAGNET}" -u "{COMP}/magnet/run_magnet.py" inputs "{CSV}" "$W/magnet"',
                                          '"{PY_MAGNET}" -u "{COMP}/magnet/run_magnet.py" geom "$W/magnet" --workers 6 --cap {CAP}']),
}


def prepare(csv, w):
    """the input files the runners read: .smi, the records table of the SGNN predictor, the NMRNet++ anchors table"""
    import pandas as pd
    d = pd.read_csv(csv, dtype=str, keep_default_na=False)
    smi = w / "molecules.smi"; smi.write_text("\n".join(d.smiles) + "\n", encoding="ascii")
    pd.DataFrame({"doi": [f"t:{i}" for i in range(len(d))], "smiles_raw": d.smiles, "cansmi": d.smiles, "solvent": d.solvent,
                  "shifts": "0", "n_peaks": 1}).to_csv(w / "records.csv", index=False)
    pd.DataFrame({"smiles": d.smiles, "canonical_rank": 0, "delta_ppm": 0.0, "n": 1, "solvent": d.solvent}).to_csv(w / "anchors.csv", index=False)
    return smi, len(d)


def count_capped(W):
    def t(f):
        try: return f.read_text(encoding="utf8", errors="ignore")
        except OSError: return ""
    n = len(re.findall(r"(?m)^CAPPED ", t(W / "log.txt")))
    n += len(re.findall(r"(?m)^TIMEOUT ", t(W / "confs.log")))
    n += t(W / "raw.json").count("TIMEOUT")
    n += sum(t(f).count("hang/crash") for f in W.glob("*.json"))
    return n


def count_predicted(W):
    try:
        o = json.load(open(W / "out.json"))
    except (OSError, ValueError):
        if (W / "prism.csv").exists():
            import pandas as pd
            return int(pd.read_csv(W / "prism.csv").NMR_processed_13C.notna().sum())
        if (W / "magnet/geom").exists():
            return len(list((W / "magnet/geom").glob("*.npz")))
        return 0
    return sum(1 for k, v in o.items() if not k.startswith("_") and isinstance(v, dict) and (v.get("13C") or v))


def run(csv, work, ckpt, tools, want):
    work.mkdir(parents=True, exist_ok=True)
    res = work / "timing.tsv"
    done = {l.split("\t")[0] for l in res.read_text(encoding="utf8").splitlines()[1:]} if res.exists() else set()
    if not res.exists():
        res.write_text("model\tdevice\tworkers\twall_s\tn_predicted\tstatus\tn_capped\n", encoding="utf8")
    sub = dict(tools, PY=tools.get("PY", sys.executable), ROOT=ROOT, COMP=COMP, HERE=HERE, CAP=CAP, CSV=Path(csv).resolve(), CKPT=ckpt)
    sub = {k: str(v).replace("\\", "/") for k, v in sub.items()}          # bash: forward slashes
    for name in want or list(MODELS):
        if name in done:
            print("skip (done):", name, flush=True); continue
        dev, wk, cmds = MODELS[name]
        W = work / ("w_" + "".join(c if c.isalnum() else "_" for c in name))
        shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True)
        smi, n = prepare(csv, W)
        s = dict(sub, SMI=str(smi).replace("\\", "/")); s["SIMPLY"] = SIMPLY.format(**s)
        env = dict(os.environ, W=str(W).replace("\\", "/"), PYTHONIOENCODING="utf-8", TIMING_CAP=str(CAP))
        print(f"{time.strftime('%H:%M:%S')} start {name}", flush=True)
        t0 = time.perf_counter(); status = "ok"
        with open(W / "log.txt", "w", encoding="utf8") as lg:
            for c in cmds:
                cmd = c.replace("{SIMPLY}", "@SIMPLY@").format(**s).replace("@SIMPLY@", s["SIMPLY"])
                r = subprocess.run([shutil.which("bash") or "bash", "-c", cmd], cwd=W, env=env, stdout=lg, stderr=subprocess.STDOUT)
                if r.returncode != 0:
                    status = f"exit {r.returncode}"; break
        wall = time.perf_counter() - t0
        npred, nc = count_predicted(W), count_capped(W)
        with open(res, "a", encoding="utf8") as f:
            f.write(f"{name}\t{dev}\t{wk}\t{wall:.1f}\t{npred}\t{status}\t{nc}\n")
        print(f"{time.strftime('%H:%M:%S')} done  {name}: {wall:.1f} s, {npred}/{n} predicted, {nc} capped, {status}", flush=True)


def table(runs):
    """runs: [(timing.tsv, n molecules)]; the first is the main set, later ones add only models missing from it
    (TL-AFE was timed on a 100-molecule set only)"""
    import pandas as pd
    d = pd.read_csv(runs[0][0], sep="\t"); n = runs[0][1]
    r = float(d.loc[d.model == "Simply2D (GPU)", "wall_s"].iloc[0])
    L = [f"Table S6.7. End-to-end timing, {n:,} molecules (cap {CAP} s per molecule)", "",
         "| model | device (workers) | wall time / s | molecules s⁻¹ | × Simply2D | predicted | capped |", "|---|---|---:|---:|---:|---:|---:|"]
    for x in d.sort_values("wall_s").itertuples():
        L.append(f"| {x.model} | {x.device} ({x.workers}) | {x.wall_s:,.1f} | {n / x.wall_s:.3g} | {x.wall_s / r:.3g} | {x.n_predicted:,} | {x.n_capped} |")
    rate = {x.model: x.wall_s / n for x in d.itertuples()}
    for f, m in runs[1:]:
        e = pd.read_csv(f, sep="\t"); r2 = float(e.loc[e.model == "Simply2D (GPU)", "wall_s"].iloc[0])
        for x in e[~e.model.isin(list(rate))].itertuples():
            rate[x.model] = x.wall_s / m
            L.append(f"| {x.model} ({m} molecules) | {x.device} ({x.workers}) | {x.wall_s:,.1f} | {m / x.wall_s:.3g} | "
                     f"{x.wall_s / r2:.3g} | {x.n_predicted:,} of {m} | – |")
    L += ["", f"Table S6.8. Time to predict {CORPUS_N:,} structures at the rates above", "", "| model | time |", "|---|---:|"]
    for k, s in sorted(rate.items(), key=lambda kv: kv[1]):
        s *= CORPUS_N
        L.append(f"| {k} | {s / 3600:.1f} h = {s / 86400:.1f} d |")
    print("\n".join(L))


def corpus(records, work, ckpt):
    """the operation the relabelling loop needs: every unique structure of the corpus, end to end from SMILES"""
    import pandas as pd
    sys.path.insert(0, str(ROOT / "simply2d"))
    t_all = time.perf_counter()
    d = pd.read_csv(records, usecols=["cansmi", "solvent"], dtype=str)
    sol = d.assign(solvent=d.solvent.fillna("")).groupby("cansmi").solvent.agg(lambda x: x.mode().iloc[0]).to_dict()
    smis = sorted(sol); t_read = time.perf_counter() - t_all
    print(f"{len(smis):,} structures read in {t_read:.0f} s", flush=True)
    from predict import build_store, predict
    t0 = time.perf_counter(); st = build_store(smis, sol, work, procs=16); t_store = time.perf_counter() - t0
    print(f"features + positional encodings {t_store:.0f} s", flush=True)
    t0 = time.perf_counter(); P = predict(Path(ckpt), st, "cuda"); t_gpu = time.perf_counter() - t0
    total = time.perf_counter() - t_all
    print(f"structures {len(smis):,}; predicted {len(P):,}\nread corpus + pick solvent {t_read:.0f} s\n"
          f"features + positional encodings (16 CPU workers) {t_store:.0f} s\nmodel load + GPU forward {t_gpu:.0f} s\n"
          f"total {total:.0f} s = {total / 60:.1f} min; {len(smis) / total:.0f} structures/s")
    json.dump(sorted(set(smis) - set(P)), open(work / "not_predicted.json", "w"))


def _csp5_one(smi):
    from collections import defaultdict
    import csp5.api as A
    res = A.predict_smiles([smi], nucleus="13C", num_conformers=10, num_workers=1, device="cpu")
    acc = defaultdict(list)
    for r in res.predictions.itertuples(index=False):
        acc[int(r.atom_index)].append(r.shift_ppm)
    return {str(i): sum(v) / len(v) for i, v in acc.items()}


def csp5(smi_file, out_file):
    """CSP5 13C, 10 conformers, 1 worker, CPU, one molecule per call in a capped persistent worker"""
    sys.path.insert(0, str(COMP))
    from capped_map import capped_imap
    smis = open(smi_file).read().split(); cap = float(os.environ.get("TIMING_CAP", CAP)); out = {}
    for k, (i, st, r) in enumerate(capped_imap(_csp5_one, smis, workers=1, cap=cap)):
        if st == "ok" and r:
            out[smis[i]] = {"13C": r}
        if k % 250 == 0:
            print(f"{k}/{len(smis)}", flush=True)
    json.dump(out, open(out_file, "w"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    opt = lambda k: a[a.index(k) + 1] if k in a else None
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    if a[0] == "run":
        tools = json.load(open(opt("--tools"))) if opt("--tools") else {}
        run(pos[1], Path(pos[2]), opt("--ckpt"), tools, pos[3:])
    elif a[0] == "table":
        table([(pos[k], int(pos[k + 1])) for k in range(1, len(pos) - 1, 2)])
    elif a[0] == "corpus":
        corpus(pos[1], Path(pos[2]), opt("--ckpt"))
    elif a[0] == "csp5":
        csp5(pos[1], pos[2])
    else:
        sys.exit(__doc__)
