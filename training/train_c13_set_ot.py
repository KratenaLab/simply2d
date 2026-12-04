"""Entropic optimal-transport (Sinkhorn) set term for square records (SI S4.4; --set_loss sinkhorn): cost
C_ij = |env_i - line_j| in normalised units, transport plan at temperature tau, loss = sum of P_ij C_ij; the other
record kinds keep the exact L1 dynamic programmes of train_c13_set.py. An optional assignment prior (prior_nodes)
biases the plan towards the store's assigned labels; the paper models do not use it.
"""
import numpy as np
import torch
import torch.nn.functional as F

from train_c13_set import (_pad_plan, _pad_rows, degenerate_cost,  # noqa: F401
                           inject_cost)

PAD_COST = 1.0e3          # normalised units; exp(-PAD_COST / tau) == 0
LAST_PEAK = float("nan")  # mean over real rows of max_j P_ij, for the log
PRIOR_TOL = 0.5           # ppm: an assigned shift steers the plan only toward a peak within this distance


def sinkhorn_plan(C, valid_r, valid_c, tau, iters):
    """Balanced entropic plan with unit mass on every valid row and column.

    C: (B, W, W) cost, already PAD_COST on invalid pairs. valid_r/valid_c:
    (B, W) bool. Log-domain so tau can be small; invalid rows/columns get
    log-mass -inf, which zeroes their plan entries without producing NaN
    because every row of logK is finite.
    """
    logK = -C / tau
    neg_inf = torch.finfo(logK.dtype).min
    loga = torch.zeros_like(valid_r, dtype=logK.dtype).masked_fill(~valid_r, neg_inf)
    logb = torch.zeros_like(valid_c, dtype=logK.dtype).masked_fill(~valid_c, neg_inf)
    u = torch.zeros_like(loga)
    v = torch.zeros_like(logb)
    for _ in range(iters):
        u = loga - torch.logsumexp(logK + v[:, None, :], dim=2)
        v = logb - torch.logsumexp(logK + u[:, :, None], dim=1)
    P = torch.exp(logK + u[:, :, None] + v[:, None, :])
    return P * (valid_r[:, :, None] & valid_c[:, None, :])


def set_loss_sinkhorn(pred_nodes, packed, y_mean, y_std, device, degen_rule,
                      tau, iters=20, prior_nodes=None, prior_beta=0.0):
    """Drop-in for `train_c13_set.set_loss` with the square kind on Sinkhorn.

    Returns (size-weighted mean cost over matched pairs, n_spectra), the
    same contract as train_c13_set.set_loss, so the trainer's bookkeeping is shared.

    ASSIGNMENT PRIOR. `prior_nodes` (same shape as
    pred_nodes, normalised units, NaN where a node has no assigned label)
    gives each environment its assigned shift. On square spectra the PLAN is
    computed on C_ij - prior_beta * [peak j == env i's assigned peak], so the
    assignment steers which atom takes which peak, while the LOSS is still
    sum P_ij * C_ij on the true cost: the assignment is never a regression
    target, and where the model's own prediction fits another peak better by
    more than prior_beta the plan overrides it. prior_beta 0 (the default)
    is the plain Sinkhorn term. Non-square kinds keep their exact DPs
    and ignore the prior.
    """
    global LAST_PEAK
    node_idx, env_id, pk, seg, n_tot, n_env, n_pk, kind = packed
    if n_tot == 0:
        return pred_nodes.new_zeros(()), 0
    ni = torch.as_tensor(node_idx, device=device)
    ei = torch.as_tensor(env_id, device=device)
    p = pred_nodes[ni]
    summed = torch.zeros(n_tot, device=device, dtype=p.dtype).index_add(0, ei, p)
    cnt = torch.zeros(n_tot, device=device, dtype=p.dtype).index_add(
        0, ei, torch.ones_like(p))
    env = summed / cnt.clamp(min=1.0)            # per-environment mean
    pk_n = (torch.as_tensor(pk, device=device) - y_mean) / y_std

    total = env.new_zeros(())
    n_pairs = 0

    # ---- square spectra: entropic plan instead of the sort -----------------
    sq = kind == 0
    if sq.any():
        le = n_env[sq]                            # == n_pk[sq] for kind 0
        b, w = len(le), int(le.max())
        sel_e = torch.as_tensor(np.repeat(sq, n_env), device=device)
        sel_p = torch.as_tensor(np.repeat(sq, n_pk), device=device)
        slot = torch.as_tensor(_pad_plan(le, w), device=device)
        E = _pad_rows(env[sel_e], slot, b, w)             # (b, w), grad
        Pk = _pad_rows(pk_n[sel_p], slot, b, w)           # (b, w)
        valid = _pad_rows(torch.ones(int(le.sum()), device=device), slot,
                          b, w) > 0.5                       # (b, w)
        C = (E[:, :, None] - Pk[:, None, :]).abs()
        C = C.masked_fill(~(valid[:, :, None] & valid[:, None, :]), PAD_COST)
        with torch.no_grad():
            Cplan = C.detach()
            if prior_nodes is not None and prior_beta > 0:
                pv = prior_nodes[ni]
                ok = torch.isfinite(pv)
                psum = torch.zeros(n_tot, device=device, dtype=p.dtype).index_add(
                    0, ei[ok], pv[ok].to(p.dtype))
                pcnt = torch.zeros(n_tot, device=device, dtype=p.dtype).index_add(
                    0, ei[ok], torch.ones_like(pv[ok], dtype=p.dtype))
                penv = torch.where(pcnt > 0, psum / pcnt.clamp(min=1.0),
                                   torch.full_like(psum, float("nan")))
                A = _pad_rows(penv[sel_e].nan_to_num(nan=1.0e6), slot, b, w)   # (b, w); no label -> never matches
                # "env i's assigned peak": the peak of THIS spectrum nearest to its assigned shift, if within
                # PRIOR_TOL ppm (the store label is the median over replicate spectra, so it need not equal a
                # peak of this one exactly)
                d = (A[:, :, None] - Pk[:, None, :]).abs().masked_fill(~valid[:, None, :], 1.0e6)
                dmin = d.min(dim=2, keepdim=True).values
                hit = (d == dmin) & (dmin < PRIOR_TOL / float(y_std))
                Cplan = Cplan - prior_beta * hit.to(Cplan.dtype)
            plan = sinkhorn_plan(Cplan, valid, valid, tau, iters)
            LAST_PEAK = float(plan.max(dim=2).values[valid].mean())
        total = total + (plan * C).sum()
        n_pairs += int(le.sum())

    # ---- non-square spectra: the exact DPs, unchanged ----------------------
    ns = ~sq
    if ns.any():
        segs = torch.as_tensor(seg, device=device)
        order = torch.argsort(env.detach() + segs.to(env.dtype) * 1.0e4)
        env_sorted = env[order]
        for k in (1, 2):
            m = kind == k
            if not m.any():
                continue
            le, lp = n_env[m], n_pk[m]
            b2, wm, wn = len(le), int(le.max()), int(lp.max())
            E2 = _pad_rows(env_sorted[torch.as_tensor(np.repeat(m, n_env),
                                                      device=device)],
                           torch.as_tensor(_pad_plan(le, wm), device=device),
                           b2, wm)
            P2 = _pad_rows(pk_n[torch.as_tensor(np.repeat(m, n_pk),
                                                device=device)],
                           torch.as_tensor(_pad_plan(lp, wn), device=device),
                           b2, wn)
            tle = torch.as_tensor(le, device=device)
            tlp = torch.as_tensor(lp, device=device)
            if k == 1:
                total = total + degenerate_cost(E2, P2, tle, tlp, degen_rule).sum()
                n_pairs += int((lp if degen_rule == "dummy" else le).sum())
            else:
                total = total + inject_cost(E2, P2, tle, tlp).sum()
                n_pairs += int(le.sum())
    return total / max(n_pairs, 1), len(n_env)
