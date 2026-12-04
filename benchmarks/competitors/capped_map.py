"""capped_imap: run func(item) over items in `workers` persistent processes with a hard per-item wall-clock cap, so
that no model can hang on one molecule (the speed comparison uses a 60 s cap for every model).

A worker that exceeds `cap` seconds on one item is killed and replaced; the item yields ("CAPPED", None) and one line
'CAPPED <label>' is printed (the timing harness counts these). Workers are persistent, so start-up is paid once per
worker (plus once per kill), not per item. func must be importable at module top level (spawn context).

    for i, status, result in capped_imap(func, items, workers=6, cap=60, label=str):
        status in ("ok", "error", "CAPPED")
"""
import multiprocessing as mp
import time
import traceback
from queue import Empty


def _worker(func, inq, outq):
    while True:
        job = inq.get()
        if job is None:
            return
        i, item = job
        try:
            outq.put((i, "ok", func(item)))
        except Exception:
            outq.put((i, "error", traceback.format_exc(limit=1)))


class _Slot:
    def __init__(self, ctx, func, outq):
        self.inq = ctx.Queue()
        self.p = ctx.Process(target=_worker, args=(func, self.inq, outq), daemon=True)
        self.p.start()
        self.job, self.t0 = None, 0.0

    def give(self, i, item):
        self.job, self.t0 = i, time.time()
        self.inq.put((i, item))


def capped_imap(func, items, workers=1, cap=60.0, label=str):
    items = list(items)
    ctx = mp.get_context("spawn")
    outq = ctx.Queue()
    slots = [_Slot(ctx, func, outq) for _ in range(max(1, min(workers, len(items))))]
    nxt, left = 0, len(items)
    for s in slots:
        if nxt < len(items):
            s.give(nxt, items[nxt]); nxt += 1
    while left:
        try:
            i, st, res = outq.get(timeout=0.5)
            s = next((x for x in slots if x.job == i), None)
            if s is None:                      # late result of an item already capped: ignore
                continue
            s.job = None
            left -= 1
            yield i, st, res
            if nxt < len(items):
                s.give(nxt, items[nxt]); nxt += 1
        except Empty:
            pass
        for k, s in enumerate(slots):
            if s.job is not None and not s.p.is_alive() and outq.empty():   # worker crashed: fail the item at once
                i = s.job
                print(f"CRASHED {label(items[i])}", flush=True)
                left -= 1
                yield i, "error", "worker crashed"
                slots[k] = s = _Slot(ctx, func, outq)
                if nxt < len(items):
                    s.give(nxt, items[nxt]); nxt += 1
            elif s.job is not None and time.time() - s.t0 > cap:
                i = s.job
                s.p.kill(); s.p.join()
                print(f"CAPPED {label(items[i])}", flush=True)
                left -= 1
                yield i, "CAPPED", None
                slots[k] = s = _Slot(ctx, func, outq)
                if nxt < len(items):
                    s.give(nxt, items[nxt]); nxt += 1
    for s in slots:
        s.inq.put(None)
    for s in slots:
        s.p.join(timeout=5)
        if s.p.is_alive():
            s.p.kill()
