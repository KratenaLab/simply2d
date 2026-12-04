"""CASCADE 1.0 (Guan et al., Chem. Sci. 2021; github.com/patonlab/CASCADE) on a SMILES list, with a per-molecule
wall-clock cap and resumable output.

The model code is cascade_model.py (conformers, Boltzmann weighting, 13C and 1H heads of CASCADE's own apply.py with
explicit paths); its source is executed without its trailing main() call, so every prediction is made exactly as there.
This driver adds:
  * N worker processes, each loading the two models once, fed one molecule at a time;
  * a molecule that runs past --cap seconds (RDKit embedding of some natural products never returns) is recorded as
    TIMEOUT and its worker is restarted;
  * every result is appended to <out>l at once, and a restart skips what is there;
  * at the end <out>l is folded into <out>: {smiles: {"13C": {atom: ppm}, "1H": {heavy atom: mean ppm}}}.

usage: python -I run_cascade1.py <smi> <out.json> --models <CASCADE>/cascade-Jupyternotebook-SMILES/models [--workers 6] [--cap 600]
"""
import argparse
import json
import multiprocessing as mp
import os
import time

RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cascade_model.py")


def model_argv(models):
    return [RUNNER, models, models + "/cascade/trained_model/best_model.hdf5", "0.1",
            models + "/cascade/trained_model/best_model_H_DFTNN.hdf5", "-", "-"]


def worker(conn, argv):
    import sys
    sys.argv = argv
    src = open(RUNNER, encoding="utf-8").read()
    assert src.rstrip().endswith("main()")
    g = {"__name__": "cascade_runner", "__file__": RUNNER}
    exec(compile(src.rstrip()[:-len("main()")], RUNNER, "exec"), g)
    mc = g["load_model"](g["c_model"], custom_objects=g["CUSTOM"])
    mh = g["load_model"](g["h_model"], custom_objects=g["CUSTOM"])
    np = g["np"]
    conn.send("ready")
    while True:
        s = conn.recv()
        if s is None:
            return
        try:
            confs, mol = g["conformers"](s)
            c = g["predict"](confs, mc, g["c_delta"], 6)
            h = g["predict"](confs, mh, 0.1, 1)
            hh = {}
            for hi, v in h.items():
                hh.setdefault(mol.GetAtomWithIdx(hi).GetNeighbors()[0].GetIdx(), []).append(v)
            conn.send({"smiles": s, "n_confs": len(confs),
                       "13C": {str(i): round(v, 3) for i, v in sorted(c.items())},
                       "1H": {str(i): round(float(np.mean(v)), 3) for i, v in sorted(hh.items())}})
        except Exception as ex:
            conn.send({"smiles": s, "status": "FAILED " + repr(ex)})


class Slot:
    def __init__(self, argv):
        self.argv = argv
        self.conn, child = mp.Pipe()
        self.proc = mp.Process(target=worker, args=(child, argv), daemon=True)
        self.proc.start()
        self.ready = False
        self.job = None
        self.t0 = 0.0

    def kill(self):
        self.proc.terminate()
        self.proc.join(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("smi")
    ap.add_argument("out")
    ap.add_argument("--models", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cap", type=float, default=600.0)
    a = ap.parse_args()
    smis = [l.strip().split()[0] for l in open(a.smi) if l.strip()]
    jl = a.out + "l"
    done = set()
    if os.path.exists(jl):
        done = {json.loads(l)["smiles"] for l in open(jl) if l.strip()}
    todo = [s for s in smis if s not in done]
    print(f"{len(smis)} molecules, {len(done)} already in {jl}, {len(todo)} to run; "
          f"{a.workers} workers, cap {a.cap:.0f} s", flush=True)
    log = open(jl, "a")
    argv = model_argv(a.models)
    slots = [Slot(argv) for _ in range(a.workers)]
    n = len(done)
    t_start = time.time()
    while todo or any(sl.job for sl in slots):
        for i, sl in enumerate(slots):
            if sl.job and time.time() - sl.t0 > a.cap:
                rec = {"smiles": sl.job, "status": f"TIMEOUT {a.cap:.0f}s"}
                log.write(json.dumps(rec) + "\n"); log.flush()
                n += 1
                print(n, sl.job, rec["status"], flush=True)
                sl.kill()
                slots[i] = sl = Slot(argv)
            if sl.conn.poll():
                msg = sl.conn.recv()
                if msg == "ready":
                    sl.ready = True
                else:
                    msg["seconds"] = round(time.time() - sl.t0, 1)
                    log.write(json.dumps(msg) + "\n"); log.flush()
                    n += 1
                    print(n, msg["smiles"], (msg["status"] if "status" in msg else f"{msg['n_confs']} confs"),
                          f"{msg['seconds']}s  [{(time.time() - t_start) / 60:.0f} min]", flush=True)
                    sl.job = None
            if sl.ready and sl.job is None and todo:
                sl.job = todo.pop(0)
                sl.t0 = time.time()
                sl.conn.send(sl.job)
        time.sleep(0.2)
    for sl in slots:
        sl.conn.send(None)
    log.close()

    res, bad = {}, []
    for l in open(jl):
        r = json.loads(l)
        if "status" in r:
            bad.append((r["smiles"], r["status"]))
        else:
            res[r["smiles"]] = {"13C": r["13C"], "1H": r["1H"]}
    json.dump(res, open(a.out, "w"), indent=1)
    print("done", len(res), "ok", len(bad), "failed/timeout", flush=True)
    for s, st in bad:
        print("  ", st[:60], s)


if __name__ == "__main__":
    main()
