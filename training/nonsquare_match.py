"""Exact monotone matching for the NON-SQUARE 13C records, batched on GPU.

WHAT THIS IS FOR. Set supervision trains a molecule's predicted shift
multiset against its observed peak multiset. For a SQUARE record the optimal
matching is sorted-to-sorted (1-D optimal transport with a convex cost is
monotone), so a sort suffices there. About 30% of the records are not
square:

  DEGENERATE   n_env > n_peaks  (about 13.5% of spectra)
  EXTRA_PEAK   n_env < n_peaks  (about 16.4% of spectra)

THE CONVENTION, AND WHY THERE IS A CHOICE. CSP5 squares the cost matrix with
DUMMY rows or columns matched at zero cost, then solves the assignment. That
makes both non-square cases the same problem: match the SHORTER list
injectively into the longer one and let the surplus go free. For extra-peak
records this is uncontroversial -- the spare peaks are solvent, impurity or
rotamer, and forcing the model to explain them would teach it to invent
carbons.

For DEGENERATE records the dummy convention says something less obvious: the
surplus ENVIRONMENTS are simply unsupervised by that record. The competing
reading is that they are not surplus at all -- the environments coincide
under the linewidth and several share one peak -- which demands a SURJECTION
(every peak explained, every environment placed) rather than an injection.

Degenerate records are mostly CROWDED rather than truncated (many more close
peak pairs per spectrum than square records, and usually only one environment
more than peaks), so the coincidence reading is plausible too.

Both rules are therefore implemented and selected by the trainer's
`--degen-rule`:

  dummy     (DEFAULT; used for the paper models) surplus lines or
            environments matched at zero cost, as in CSP5.
  surject   the coincidence reading. Every peak is explained and every
            environment placed.

WHY EXACT IS AFFORDABLE. Both problems look like O(m*n) dynamic programs
needing an anti-diagonal wavefront. They are not: with the cost convex on a
line the optimal matching is monotone, and each DP collapses to a recurrence
over ROWS ONLY -- m sequential steps whose inner dimension is fully
vectorised over the long list AND over the batch.

  INJECT   A[i][j] = min( A[i][j-1], A[i-1][j-1] + c[i][j] )
                   = cummin_j( A[i-1][j-1] + c[i][j] )   -- one torch.cummin
  SURJECT  B[i][j] = c[i][j] + min( B[i-1][j], B[i-1][j-1] )
                   -- depends on row i-1 only, a plain elementwise step

m is 18 at the median and 39 at p99, so a batch costs ~40 small kernels.

`--verify` checks both against independent references:

  INJECT   vs scipy.optimize.linear_sum_assignment on the RECTANGULAR cost
           matrix, which optimises WITHOUT the monotone constraint.
           Agreement is therefore also a check that monotonicity costs
           nothing here, in BOTH orientations.
  SURJECT  vs brute-force enumeration of every monotone surjection on small
           cases -- this one is not an assignment problem and scipy cannot
           express it.

Usage:  python training/nonsquare_match.py --verify
"""
import argparse

import torch

BIG = 1.0e9


def _shift_right(row):
    """row[:, j-1] with BIG in column 0 -- the 'previous long-list slot'."""
    return torch.cat([torch.full_like(row[:, :1], BIG), row[:, :-1]], dim=1)


def _cost(short, long_, n_long):
    """(B, M, N) |short_i - long_j|, padded LONG columns made unusable."""
    B, N = long_.shape
    c = (short.unsqueeze(2) - long_.unsqueeze(1)).abs()
    j = torch.arange(N, device=long_.device).view(1, 1, N)
    return torch.where(j < n_long.view(B, 1, 1), c, torch.full_like(c, BIG))


def inject_cost(short, long_, n_short, n_long):
    """Total |dev| of the best monotone INJECTION of `short` into `long_`.

    Surplus entries of `long_` are free. This is CSP5's dummy convention:
    padding the short side with zero-cost dummies and solving the squared
    assignment gives exactly this value.

    short (B, M) and long_ (B, N) must be sorted ascending per row and padded;
    gradients flow through whichever of them requires grad. Returns (B,) —
    a SUM, so the caller picks the normaliser.
    """
    c = _cost(short, long_, n_long)
    B, M, _ = c.shape
    live = (torch.arange(M, device=c.device).view(1, M)
            < n_short.view(B, 1))
    # A[-1][j] = 0 for every j, so the first row needs no shift
    row = torch.cummin(c[:, 0, :], dim=1).values
    for i in range(1, M):
        nxt = torch.cummin(_shift_right(row) + c[:, i, :], dim=1).values
        # rows past this spectrum's short length carry the row forward, so
        # the answer stays readable at the final row for every spectrum
        row = torch.where(live[:, i:i + 1], nxt, row)
    return row.gather(1, (n_long - 1).clamp(min=0).view(B, 1)).squeeze(1)


def surject_cost(env, peak, n_env, n_peak):
    """Total |dev| of the best monotone SURJECTION of `env` onto `peak`.

    Every peak is explained and every environment is placed, so several
    environments may share one peak. Requires n_env >= n_peak.
    """
    c = _cost(env, peak, n_peak)
    B, M, _ = c.shape
    live = (torch.arange(M, device=c.device).view(1, M) < n_env.view(B, 1))
    # B[0][0] = c[0][0]; B[0][j>0] = BIG -- peak j cannot be the first
    row = torch.cat([c[:, 0, :1],
                     torch.full_like(c[:, 0, 1:], BIG)], dim=1)
    for i in range(1, M):
        nxt = c[:, i, :] + torch.minimum(row, _shift_right(row))
        row = torch.where(live[:, i:i + 1], nxt, row)
    return row.gather(1, (n_peak - 1).clamp(min=0).view(B, 1)).squeeze(1)


def degenerate_cost(env, peak, n_env, n_peak, rule="dummy"):
    """Dispatch for n_env > n_peak. See the module docstring for the choice."""
    if rule == "dummy":
        # inject the PEAKS into the environments: surplus environments free
        return inject_cost(peak, env, n_peak, n_env)
    if rule == "surject":
        return surject_cost(env, peak, n_env, n_peak)
    raise ValueError(f"unknown degenerate rule {rule!r}")


# ---------------------------------------------------------------- references

def _ref_inject(s, l):
    """Optimal injective matching by scipy, WITHOUT the monotone constraint."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    c = np.abs(np.asarray(s)[:, None] - np.asarray(l)[None, :])
    r, cc = linear_sum_assignment(c)
    return float(c[r, cc].sum())


def _ref_surject(e, p):
    """Brute force over every monotone surjection of envs onto peaks."""
    import itertools
    m, n = len(e), len(p)
    if n == 1:
        return float(sum(abs(x - p[0]) for x in e))
    best = float("inf")
    for cuts in itertools.combinations(range(1, m), n - 1):
        bounds = (0,) + cuts + (m,)
        tot = sum(abs(e[k] - p[g])
                  for g in range(n)
                  for k in range(bounds[g], bounds[g + 1]))
        best = min(best, tot)
    return best


def _pack(cases):
    M = max(len(s) for s, _ in cases)
    N = max(len(l) for _, l in cases)
    S = torch.zeros(len(cases), M, dtype=torch.float64)
    L = torch.zeros(len(cases), N, dtype=torch.float64)
    ns = torch.zeros(len(cases), dtype=torch.long)
    nl = torch.zeros(len(cases), dtype=torch.long)
    for i, (s, l) in enumerate(cases):
        S[i, :len(s)] = torch.as_tensor(s)
        L[i, :len(l)] = torch.as_tensor(l)
        ns[i], nl[i] = len(s), len(l)
    return S, L, ns, nl


def verify(n_cases=2000, seed=0):
    import numpy as np
    rng = np.random.RandomState(seed)
    print(f"verifying {n_cases} random cases per rule\n")

    # INJECT, both orientations -- extra-peak records inject environments
    # into peaks, degenerate records under the dummy convention inject peaks
    # into environments. Same code path, so both are exercised.
    for label in ("EXTRA_PEAK  (envs -> peaks)",
                  "DEGENERATE  (peaks -> envs, dummy convention)"):
        cases = []
        for _ in range(n_cases):
            m = rng.randint(1, 12)
            n = m + rng.randint(1, 7)
            cases.append((np.sort(rng.uniform(-2, 6, m)),
                          np.sort(rng.uniform(-2, 6, n))))
        S, L, ns, nl = _pack(cases)
        got = inject_cost(S, L, ns, nl).numpy()
        worst = max(abs(got[i] - _ref_inject(s, l))
                    for i, (s, l) in enumerate(cases))
        bad = sum(abs(got[i] - _ref_inject(s, l)) > 1e-9
                  for i, (s, l) in enumerate(cases))
        print(f"{label}: {n_cases - bad}/{n_cases} identical to scipy, "
              f"worst absolute difference {worst:.3e}")

    cases = []
    for _ in range(n_cases):
        n = rng.randint(1, 5)
        m = n + rng.randint(1, 5)
        cases.append((np.sort(rng.uniform(-2, 6, m)),
                      np.sort(rng.uniform(-2, 6, n))))
    E, P, ne, np_ = _pack(cases)
    got = surject_cost(E, P, ne, np_).numpy()
    worst = max(abs(got[i] - _ref_surject(e, p))
                for i, (e, p) in enumerate(cases))
    bad = sum(abs(got[i] - _ref_surject(e, p)) > 1e-9
              for i, (e, p) in enumerate(cases))
    print(f"DEGENERATE  (surjection, coincidence reading): "
          f"{n_cases - bad}/{n_cases} identical to brute force, "
          f"worst absolute difference {worst:.3e}")

    # the two degenerate rules must DISAGREE, or the choice would be moot
    d_dummy = degenerate_cost(E, P, ne, np_, "dummy")
    d_surj = degenerate_cost(E, P, ne, np_, "surject")
    print(f"\ndummy vs surject on the same {n_cases} degenerate cases: "
          f"mean cost {float(d_dummy.mean()):.4f} vs "
          f"{float(d_surj.mean()):.4f}; they differ on "
          f"{int((d_dummy - d_surj).abs().gt(1e-9).sum()):,} of {n_cases}")

    # gradient sanity: the loss must move the predictions it matched, and
    # must NOT move anything through a skipped peak
    e = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    p = torch.tensor([[0.0, 1.05, 2.9, 9.0]])
    cost = inject_cost(e, p, torch.tensor([3]), torch.tensor([4]))
    cost.backward()
    print(f"\ngradient through INJECT: {e.grad.tolist()} "
          f"(cost {float(cost):.4f}; the 9.0 peak must be skipped)")

    e2 = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)
    p2 = torch.tensor([[1.1, 3.9]])
    c_d = degenerate_cost(e2, p2, torch.tensor([4]), torch.tensor([2]),
                          "dummy")
    c_d.backward()
    g_dummy = e2.grad.tolist()
    e2.grad = None
    c_s = degenerate_cost(e2, p2, torch.tensor([4]), torch.tensor([2]),
                          "surject")
    c_s.backward()
    print(f"gradient through DEGENERATE dummy   : {g_dummy} "
          f"(cost {float(c_d):.4f}; envs 2.0/3.0 unsupervised)")
    print(f"gradient through DEGENERATE surject : {e2.grad.tolist()} "
          f"(cost {float(c_s):.4f}; every env placed)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--cases", type=int, default=2000)
    a = ap.parse_args()
    if a.verify:
        verify(a.cases)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
