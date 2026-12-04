"""nmrshiftdb2 HOSE-code predictor (predictorc.jar / predictorh.jar of nmrshiftdb2, CDK 2.5; TestSdf, sphere 4, solvent
CDCl3) on a SMILES list, in chunks with a per-chunk timeout; a chunk that hangs is bisected down to the single molecule
responsible, which is recorded as a failure (<out>.fail.json).
13C: one shift per carbon. 1H (--h1): the predictor runs on the explicit-H structure and the H shifts are averaged per
carbon. Output {smiles: {"13C" or "1H": {heavy atom: ppm}}}; resumable.

usage: python -I run_hose.py <structures.smi> <workdir> <out.json> --hose-dir <folder with predictorc.jar,
       predictorh.jar, cdk-2.5.jar> [--java <java executable>] [--chunk 25] [--timeout 60] [--h1]
"""
import json, os, subprocess, sys, time
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")
smi_f, work, out_f = sys.argv[1:4]
CH = int(sys.argv[sys.argv.index("--chunk") + 1]) if "--chunk" in sys.argv else 25
TO = int(sys.argv[sys.argv.index("--timeout") + 1]) if "--timeout" in sys.argv else 120
H1 = "--h1" in sys.argv
H = sys.argv[sys.argv.index("--hose-dir") + 1]
# call the java executable itself: a launcher stub that spawns a child process would outlive the timeout
JAVA = sys.argv[sys.argv.index("--java") + 1] if "--java" in sys.argv else "java"
os.makedirs(work, exist_ok=True)
smis = [l.split()[0] for l in open(smi_f) if l.strip()]
res = json.load(open(out_f)) if os.path.exists(out_f) else {}
fail = json.load(open(out_f + ".fail.json")) if os.path.exists(out_f + ".fail.json") else {}


def run(batch):
    """-> {smiles: {idx: ppm}} or None on timeout/crash"""
    sdf = os.path.join(work, "chunk.sdf")
    w = Chem.SDWriter(sdf)
    hm = []
    for s in batch:
        m = Chem.MolFromSmiles(s)
        if H1: m = Chem.AddHs(m)                    # H appended after the heavy atoms: heavy indices unchanged
        AllChem.Compute2DCoords(m); w.write(m); hm.append(m)
    w.close()
    try:
        p = subprocess.run([JAVA, "-Xmx6g", "-cp", os.pathsep.join([f"{H}/{'predictorh' if H1 else 'predictorc'}.jar", f"{H}/cdk-2.5.jar"]), "TestSdf", sdf, "4", "Chloroform-D1 (CDCl3)"],
                           capture_output=True, text=True, timeout=TO)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0:
        return None
    out = {s: {} for s in batch}; acc = {}
    for line in p.stdout.splitlines():
        q = line.split()
        if len(q) == 3 and q[0].isdigit():
            mi, ai, v = int(q[0]), int(q[1]), float(q[2])
            if H1:
                a = hm[mi].GetAtomWithIdx(ai)
                if a.GetAtomicNum() == 1 and a.GetNeighbors()[0].GetAtomicNum() == 6:
                    acc.setdefault((mi, a.GetNeighbors()[0].GetIdx()), []).append(v)
            else:
                out[batch[mi]][q[1]] = round(v, 3)
    for (mi, c), v in acc.items(): out[batch[mi]][str(c)] = round(sum(v) / len(v), 3)
    return out


def solve(batch):
    r = run(batch)
    if r is not None:
        for s, d in r.items():
            if d: res[s] = {("1H" if H1 else "13C"): d}
            else: fail[s] = "no carbon predicted"
        return
    if len(batch) == 1:
        fail[batch[0]] = f"hang/crash (> {TO} s)"; return
    h = len(batch) // 2
    solve(batch[:h]); solve(batch[h:])


todo = [s for s in smis if s not in res and s not in fail and Chem.MolFromSmiles(s) is not None]
t0 = time.time()
for k in range(0, len(todo), CH):
    solve(todo[k:k + CH])
    json.dump(res, open(out_f, "w")); json.dump(fail, open(out_f + ".fail.json", "w"), indent=1)
    print(f"{time.strftime('%H:%M:%S')} {min(k + CH, len(todo))}/{len(todo)}; ok {len(res)}, failed {len(fail)}; {time.time()-t0:.0f} s", flush=True)
print("DONE", len(res), "predicted,", len(fail), "failed", flush=True)
