"""Independent DFT check of the eight structure-revision cases (Figure 6). All calculations of the paper were run with
this script on one desktop computer (Windows, ORCA 7.0).

Protocol (DP4+ level of Grimblat, Zanardi, Sarotti, JOC 2015):
  1. RDKit embedding of every relative stereoisomer left open in the published SMILES (each candidate later gets its
     best-fitting isomer, i.e. the published structure is given every benefit of the doubt)
  2. conformer search: RDKit ETKDGv3 -> MMFF94 prefilter -> GFN2-xTB/ALPB(solvent of the published list)
     optimisation -> duplicates removed -> window 3 kcal/mol (GOAT was replaced: its MPI mode hung repeatedly on
     Windows)
  3. B3LYP/6-31G(d) optimisation of the MAX_OPT (10) lowest GOAT conformers (gas phase, as in DP4+)
  4. GIAO mPW1PW91/6-31+G(d,p), CPCM(solvent), on the conformers within 3 kcal/mol (B3LYP), at most MAX_NMR (6)
  TMS is computed with the same protocol as the reference.

Scheduling: every ORCA step is a task in one priority queue served by --slots worker threads, each running ORCA with
--nprocs cores. Priority follows the job order: first the published and the proposed structure of every panel (their
first stereoisomer), then the remaining stereoisomers and alternatives. A structure's conformer optimisations and NMR
calculations run in parallel as soon as their inputs exist. With --slots 1 this is the sequential desktop run.

Resumable: a step whose output ends normally is never rerun and its input is never rewritten (the echoed input in the
.out file records the cores it ran on). Wall times go to timings.csv.

  python dft_pipeline.py [--panels DHAGBCEF] [--slots 1] [--nprocs 10] [--maxcore 4000]
                         [--orca <path to orca>] [--xtb <path to xtb>] [--work runs]
"""
import argparse
import csv
import itertools
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
CASES_DEFAULT = Path(os.environ.get("SIMPLY2D_DATA", "data")) / "revisions" / "cases.csv"
XTB_WINDOW, DFT_WINDOW = 3.0, 3.0  # kcal/mol
MAX_OPT, MAX_NMR = 10, 6
HARTREE_KCAL = 627.509

SOLV = {  # list solvent -> (ALPB name, CPCM name)
    "CDCl3": ("chloroform", "Chloroform"),
    "DMSO-d6": ("dmso", "DMSO"),
    "C6D6": ("benzene", "Benzene"),
}

OPT_KW = "! B3LYP 6-31G(d) RIJCOSX AutoAux Opt TightSCF"
NMR_KW = "! mPW1PW 6-31+G(d,p) RIJCOSX AutoAux NMR TightSCF CPCM({cpcm})"

CFG = argparse.Namespace()        # filled in main()
_LOG = threading.Lock()
_TIM = threading.Lock()


def log(*a):
    with _LOG:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ the scheduler
class Scheduler:
    """priority queue of ORCA steps served by CFG.slots worker threads"""

    def __init__(self, slots):
        self.q = queue.PriorityQueue()
        self.seq = itertools.count()
        for _ in range(slots):
            threading.Thread(target=self._work, daemon=True).start()

    def submit(self, prio, fn, *args):
        f = Future()
        self.q.put((prio, next(self.seq), f, fn, args))
        return f

    def _work(self):
        while True:
            _, _, f, fn, args = self.q.get()
            try:
                f.set_result(fn(*args))
            except BaseException as e:        # noqa: BLE001 - reported by the waiting structure
                f.set_exception(e)


def orca_task(sch, prio, inp, text, tag, step):
    """an ORCA step as a Future; a step that already finished does not wait for a slot"""
    out = inp.with_suffix(".out")
    if ok(out):
        f = Future(); f.set_result(out); return f
    return sch.submit(prio, run_orca, inp, text, tag, step)


# ------------------------------------------------------------------------------------------------------ ORCA I/O
def ok(out):
    return out.exists() and "ORCA TERMINATED NORMALLY" in out.read_text(errors="ignore")


def header():
    return f"%pal nprocs {CFG.nprocs} end\n%maxcore {CFG.maxcore}\n"


STALL_MIN = 90      # no file written in the job folder for this long -> the job is hung (seen once: GOAT/MS-MPI)


def _kill_tree(proc):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        import signal
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _last_write(folder):
    """newest modification time in a folder; files that vanish during the scan (ORCA/xtb temp files) are skipped"""
    newest = 0.0
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return time.time()
    for e in entries:
        try:
            if e.is_file():
                newest = max(newest, e.stat().st_mtime)
        except OSError:
            continue
    return newest


def run_orca(inp, text, tag, step, attempts=2):
    """write inp (only if the step has not finished) and run it; a job that writes nothing for STALL_MIN minutes is
    killed and started again (once); whatever happens, the ORCA process does not outlive this call"""
    out = inp.with_suffix(".out")
    if ok(out):
        return out
    inp.write_text(text)
    for attempt in range(1, attempts + 1):
        t0 = time.time()
        kw = ({"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt"
              else {"start_new_session": True})
        stalled = False
        with open(out, "w") as fh:
            proc = subprocess.Popen([CFG.orca, inp.name], cwd=inp.parent, stdout=fh, stderr=subprocess.STDOUT, **kw)
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=60)          # returns as soon as ORCA ends; otherwise check for a stall
                    except subprocess.TimeoutExpired:
                        if time.time() - _last_write(inp.parent) > STALL_MIN * 60:
                            stalled = True
                            break
            finally:
                if proc.poll() is None:
                    _kill_tree(proc)
                    proc.wait()
        dt = time.time() - t0
        with _TIM, open(CFG.timings, "a", newline="") as fh:
            csv.writer(fh).writerow([tag, step, inp.parent.name, f"{dt:.1f}", ok(out) and not stalled])
        if stalled:
            log(f"  STALLED ({STALL_MIN} min without output), killed: {inp} - attempt {attempt}/{attempts}")
            continue
        if not ok(out):
            log("  FAILED", inp)
        return out
    return out


def read_multixyz(path):
    lines = path.read_text().splitlines()
    i, out = 0, []
    while i < len(lines) and lines[i].strip():
        n = int(lines[i]); comment = lines[i + 1]
        e = float(re.findall(r"-?\d+\.\d+", comment)[0])
        out.append((e, lines[i + 2:i + 2 + n]))
        i += n + 2
    return out


def same_topology(mol, xyz_lines):
    """the conformer keeps the heavy-atom connectivity of the input (xtb may isomerise)"""
    from rdkit.Chem import rdDetermineBonds
    m = Chem.MolFromXYZBlock(f"{len(xyz_lines)}\n\n" + "\n".join(xyz_lines))
    try:
        rdDetermineBonds.DetermineConnectivity(m)
    except Exception:
        return False

    def heavy_edges(x):
        return {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in x.GetBonds()
                if b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1}
    return heavy_edges(m) == heavy_edges(mol)


def final_energy(out):
    e = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", out.read_text(errors="ignore"))
    return float(e[-1]) if e else None


def shieldings(out):
    blk = out.read_text(errors="ignore").split("CHEMICAL SHIELDING SUMMARY")[-1]
    return {int(a): float(s) for a, s in re.findall(r"^\s+(\d+)\s+C\s+(-?\d+\.\d+)", blk, re.M)}


# ------------------------------------------------------------------------------------ conformer search (no MPI)
def n_confs(mol):
    from rdkit.Chem import rdMolDescriptors
    rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    return 50 if rot <= 3 else 150 if rot <= 7 else 300


def xtb_opt(folder, xyz_block, alpb):
    """GFN2-xTB optimisation with ALPB in its own folder (1 core); returns (energy Eh, xyz lines) or None"""
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "xtbopt.xyz"
    if not done.exists():
        (folder / "in.xyz").write_text(xyz_block)
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_STACKSIZE="500M")
        kw = ({"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {})
        try:
            with open(folder / "xtb.out", "w") as fh:
                subprocess.run([CFG.xtb, "in.xyz", "--opt", "--gfn", "2", "--alpb", alpb, "-P", "1"],
                               cwd=folder, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=1800, **kw)
        except subprocess.TimeoutExpired:
            return None
    if not done.exists():
        return None
    lines = done.read_text().splitlines()
    m = re.search(r"energy:\s*(-?\d+\.\d+)", lines[1])
    return (float(m.group(1)), lines[2:2 + int(lines[0])]) if m else None


def conformer_search(d, mol, mol0, alpb, tag):
    """RDKit ETKDGv3 conformers -> MMFF94 -> heavy-atom RMSD 0.5 A / 15 kcal/mol MMFF prefilter (<= 60) ->
    GFN2-xTB/ALPB optimisation (one core each, CFG.xtb_workers in parallel) -> connectivity and configuration kept ->
    duplicates (dE < 0.1 kcal/mol and heavy-atom RMSD < 0.125 A) removed -> window XTB_WINDOW. Writes
    conformers.xyz (energies in the comment lines, sorted) and confsearch.out (cores, timing)."""
    ens_file = d / "conformers.xyz"
    if ens_file.exists():
        return ens_file
    from concurrent.futures import ThreadPoolExecutor
    from rdkit.Chem import rdMolAlign
    t0 = time.time()
    m = Chem.Mol(mol)
    ps = AllChem.ETKDGv3(); ps.randomSeed = 7; ps.pruneRmsThresh = 0.3; ps.numThreads = 0
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=n_confs(mol0), params=ps))
    res = AllChem.MMFFOptimizeMoleculeConfs(m, numThreads=0, maxIters=2000)
    cand = sorted([(e, c) for c, (conv, e) in zip(cids, res)], key=lambda t: t[0])
    h = Chem.RemoveHs(m)
    want = rel_key(mol0)
    picked = []
    for e, c in cand:
        if e - cand[0][0] > 15.0 or len(picked) >= 60:
            break
        chk = Chem.Mol(h, confId=c); Chem.AssignStereochemistryFrom3D(chk, confId=c)
        if rel_key(chk) != want:
            continue
        if all(rdMolAlign.GetBestRMS(h, h, prbId=c, refId=o) >= 0.5 for _, o in picked):
            picked.append((e, c))
    blocks = [Chem.MolToXYZBlock(m, confId=c) for _, c in picked]
    with ThreadPoolExecutor(CFG.xtb_workers) as ex:
        res = list(ex.map(lambda kb: xtb_opt(d / "xtb" / f"x{kb[0]:03d}", kb[1], alpb), enumerate(blocks)))
    ok_ = []
    for r in res:
        if r is None or not same_topology(mol, r[1]):
            continue
        xm = Chem.MolFromXYZBlock(f"{len(r[1])}\n\n" + "\n".join(r[1]))
        cm = Chem.Mol(mol)                                        # configuration check on the xtb geometry
        conf = cm.GetConformer(0) if cm.GetNumConformers() else None
        if conf is None:
            cm.RemoveAllConformers(); cm.AddConformer(Chem.Conformer(cm.GetNumAtoms()), assignId=True)
            conf = cm.GetConformer()
        for i in range(cm.GetNumAtoms()):
            conf.SetAtomPosition(i, xm.GetConformer().GetAtomPosition(i))
        hc = Chem.RemoveHs(cm); Chem.AssignStereochemistryFrom3D(hc)
        if rel_key(hc) == want:
            ok_.append((r[0], r[1], cm))
    ok_.sort(key=lambda t: t[0])
    ens = []
    for e, xyz, cm in ok_:
        if (e - ok_[0][0]) * HARTREE_KCAL > XTB_WINDOW:
            break
        hc = Chem.RemoveHs(cm)
        if any(abs(e - e2) * HARTREE_KCAL < 0.1 and rdMolAlign.GetBestRMS(hc, Chem.RemoveHs(c2)) < 0.125
               for e2, _, c2 in ens):
            continue
        ens.append((e, xyz, cm))
    tmp = ens_file.with_suffix(".tmp")
    tmp.write_text("".join(f"{len(x)}\n{e:.10f}\n" + "\n".join(x) + "\n" for e, x, _ in ens))
    tmp.replace(ens_file)
    dt = time.time() - t0
    (d / "confsearch.out").write_text(
        f"conformer search: ETKDGv3 {len(cids)} -> MMFF prefilter {len(picked)} -> GFN2-xTB/ALPB({alpb}) "
        f"{len(ok_)} kept -> {len(ens)} within {XTB_WINDOW} kcal/mol\nnprocs {CFG.xtb_workers}\n"
        f"wall {dt:.1f} s\nCONFORMER SEARCH TERMINATED NORMALLY\n")
    with _TIM, open(CFG.timings, "a", newline="") as fh:
        csv.writer(fh).writerow([tag, "confsearch", d.name, f"{dt:.1f}", True])
    return ens_file


# ------------------------------------------------------------------------------------------------ structures
def rel_key(m):
    s = Chem.MolToSmiles(m)
    mirror = Chem.MolToSmiles(Chem.MolFromSmiles(s.replace("@@", "!").replace("@", "@@").replace("!", "@")))
    return min(s, mirror)


def isomers(smiles):
    """relative stereoisomers of the open stereo elements as RDKit mols in the atom order of the cases.csv SMILES (the
    author assignments in case_assignments.csv index those atoms)"""
    m = Chem.MolFromSmiles(smiles)
    iso = {}
    opts = StereoEnumerationOptions(onlyUnassigned=True, unique=True, tryEmbedding=True)
    for x in EnumerateStereoisomers(m, options=opts):
        assert [a.GetSymbol() for a in x.GetAtoms()] == [a.GetSymbol() for a in m.GetAtoms()]
        iso.setdefault(rel_key(x), Chem.Mol(x))
    return [iso[k] for k in sorted(iso)]


def embed(mol0, path):
    """mol0: heavy-atom mol (atom order kept: heavy atoms first, H appended)"""
    m = Chem.AddHs(mol0)
    if AllChem.EmbedMolecule(m, randomSeed=7) != 0:
        return None
    AllChem.MMFFOptimizeMolecule(m)
    chk = Chem.Mol(m); Chem.AssignStereochemistryFrom3D(chk)   # fused cages can fail silently
    if rel_key(Chem.RemoveHs(chk)) != rel_key(mol0):
        return None
    path.write_text(Chem.MolToXYZBlock(m))
    return m


def tms(solvent, sch):
    d = CFG.work / f"TMS_{solvent}"; d.mkdir(parents=True, exist_ok=True)
    if not (d / "start.xyz").exists():
        embed(Chem.MolFromSmiles("C[Si](C)(C)C"), d / "start.xyz")
    orca_task(sch, -1, d / "opt.inp", f"{OPT_KW}\n{header()}* xyzfile 0 1 start.xyz\n", "TMS", "opt").result()
    nmr = (f"{NMR_KW.format(cpcm=SOLV[solvent][1])}\n{header()}* xyzfile 0 1 opt.xyz\n"
           "%eprnmr Nuclei = all C {shift} end\n")
    out = orca_task(sch, -1, d / "nmr.inp", nmr, "TMS", "nmr").result()
    return float(np.mean(list(shieldings(out).values())))


def structure(prio, tag, mol0, solvent, sch):
    try:
        _structure(prio, tag, mol0, solvent, sch)
    except Exception as e:      # noqa: BLE001 - one failed structure must not stop the others
        log(f"  ERROR {tag}: {type(e).__name__}: {e}")


def _structure(prio, tag, mol0, solvent, sch):
    smi = Chem.MolToSmiles(mol0)
    d = CFG.work / tag; d.mkdir(parents=True, exist_ok=True)
    meta = d / "meta.json"
    alpb, cpcm = SOLV[solvent]
    mol = Chem.AddHs(mol0)
    if not (d / "start.xyz").exists() and embed(mol0, d / "start.xyz") is None:
        log("  embedding failed (stereo not realisable):", tag)
        json.dump({"smiles": smi, "solvent": solvent, "failed": "embed"}, open(meta, "w"))
        return
    # 1. conformer search (one slot: its xtb jobs use the cores of that slot)
    ens_file = sch.submit(prio, conformer_search, d, mol, mol0, alpb, tag).result()
    if ens_file is None or not ens_file.exists():
        log("  no conformers:", tag); return
    ens = sorted([(e, xyz) for e, xyz in read_multixyz(ens_file) if same_topology(mol, xyz)],
                 key=lambda t: t[0])[:MAX_OPT]
    # 2. DFT optimisation of the MAX_OPT lowest conformers, in parallel
    futs = []
    for k, (_, xyz) in enumerate(ens):
        c = d / f"k{k:02d}"; c.mkdir(exist_ok=True)
        if not (c / "start.xyz").exists():
            (c / "start.xyz").write_text(f"{len(xyz)}\n\n" + "\n".join(xyz) + "\n")
        futs.append((c, orca_task(sch, prio, c / "opt.inp", f"{OPT_KW}\n{header()}* xyzfile 0 1 start.xyz\n",
                                   tag, "opt")))
    opt = []
    for c, f in futs:
        out = f.result()
        e = final_energy(out) if ok(out) else None
        if e is not None and same_topology(mol, (c / "opt.xyz").read_text().splitlines()[2:]):
            opt.append((e, c))
    if not opt:
        log("  no optimised conformer:", tag); return
    emin = min(e for e, _ in opt)
    keep = sorted([(e, c) for e, c in opt if (e - emin) * HARTREE_KCAL <= DFT_WINDOW], key=lambda t: t[0])[:MAX_NMR]
    # 3. NMR, in parallel
    nmr = (f"{NMR_KW.format(cpcm=cpcm)}\n{header()}* xyzfile 0 1 opt.xyz\n%eprnmr Nuclei = all C {{shift}} end\n")
    futs = [(e, c, orca_task(sch, prio, c / "nmr.inp", nmr, tag, "nmr")) for e, c in keep]
    confs = []
    for e, c, f in futs:
        out = f.result()
        if ok(out):
            confs.append({"conf": c.name, "e_opt": e, "e_nmr": final_energy(out), "sigma": shieldings(out)})
    json.dump({"smiles": smi, "solvent": solvent, "protocol": {"max_opt": MAX_OPT, "max_nmr": MAX_NMR},
               "n_conformers": len(ens), "conformer_search": "ETKDGv3/MMFF/GFN2-xTB", "n_opt": len(opt), "opt_dirs": [f"k{k:02d}" for k in range(len(ens))],
               "nmr_dirs": [c["conf"] for c in confs], "confs": confs}, open(meta, "w"), indent=1)
    log(f"  done {tag}: {len(ens)} conformers, {len(opt)} opt, {len(confs)} NMR")


# ---------------------------------------------------------------------------------------------------------- jobs
def jobs(panels, cases):
    """(priority, panel, role, name, tag, mol, solvent, case smiles); tags as in every earlier run.
    First pass: the first stereoisomer of P and R of every panel; then the other isomers and alternatives."""
    C = pd.read_csv(cases, dtype=str, keep_default_na=False)
    first, rest = [], []
    for p in panels:
        g = C[C.panel == p]
        solvent = g[g.role == "P"].solvent.iloc[0]
        seen = set()
        for r in sorted(g.itertuples(), key=lambda r: "PRA".index(r.role)):
            for j, iso in enumerate(isomers(r.smiles)):
                key = rel_key(iso)
                if key in seen:
                    continue
                seen.add(key)
                tag = f"{p}_{r.role}_{re.sub(r'[^A-Za-z0-9]+', '', r.name)[:20]}_i{j}"
                item = (p, r.role, r.name, tag, iso, solvent, r.smiles)
                (first if (r.role in "PR" and j == 0) else rest).append(item)
    return [(k,) + it for k, it in enumerate(first + rest)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default="DHAGBCEF")
    ap.add_argument("--slots", type=int, default=1, help="ORCA jobs at the same time")
    ap.add_argument("--nprocs", type=int, default=10, help="cores per ORCA job")
    ap.add_argument("--maxcore", type=int, default=4000, help="MB per core")
    ap.add_argument("--orca", default=os.environ.get("ORCA_BIN", "orca"))
    ap.add_argument("--xtb", default=os.environ.get("XTB_BIN", "xtb"))
    ap.add_argument("--work", default=os.environ.get("DFT_WORK", "runs"))
    ap.add_argument("--cases", default=str(CASES_DEFAULT))
    ap.add_argument("--only", default="", help="comma-separated tags, or @file with them (default: all)")
    a = ap.parse_args()
    CFG.__dict__.update(slots=a.slots, nprocs=a.nprocs, maxcore=a.maxcore, orca=a.orca, xtb=a.xtb, xtb_workers=a.nprocs, work=Path(a.work),
                        timings=Path(a.work).parent / "timings.csv")
    CFG.work.mkdir(parents=True, exist_ok=True)
    if not CFG.timings.exists():
        CFG.timings.write_text("tag,step,dir,seconds,ok\n")
    J = jobs("DHAGBCEF", a.cases)          # the full job list (and its priorities) always goes to jobs.csv
    pd.DataFrame([(k, p, ro, n, t, Chem.MolToSmiles(m), so, cs) for k, p, ro, n, t, m, so, cs in J],
                 columns=["priority", "panel", "role", "name", "tag", "isomer_smiles", "solvent", "case_smiles"]
                 ).to_csv(Path(a.work).parent / "jobs.csv", index=False)
    J = [j for j in J if j[1] in a.panels]
    if a.only.startswith("@"):
        a.only = Path(a.only[1:]).read_text()
    if a.only:
        keep = set(a.only.strip().split(","))
        J = [j for j in J if j[4] in keep]
    log(f"{len(J)} structures, {CFG.slots} slot(s) x {CFG.nprocs} cores, protocol {MAX_OPT} opt / {MAX_NMR} NMR")
    sch = Scheduler(CFG.slots)
    for s in sorted({j[6] for j in J}):
        log(f"TMS {s}: sigma_C = {tms(s, sch):.3f}")
    threads = []
    for k, p, role, name, tag, mol0, solvent, _ in J:
        t = threading.Thread(target=structure, args=(k, tag, mol0, solvent, sch), daemon=True)
        t.start(); threads.append(t)
    for t in threads:
        t.join()
    log("all structures finished")


if __name__ == "__main__":
    main()
