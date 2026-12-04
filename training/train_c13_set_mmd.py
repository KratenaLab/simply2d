"""Kernel (MMD) variant of the set term for square records (Gaussian kernel on the ppm axis); the other
record kinds keep the exact L1 dynamic programmes. Selected with --set_loss mmd; not used by the paper models.
"""
import numpy as np
import torch
import torch.nn.functional as F

from train_c13_set import (_pad_plan, _pad_rows, degenerate_cost,  # noqa: F401
                           inject_cost)


def mmd2_gauss(E, P, valid, sigma):
    """(b,) squared MMD between the valid entries of E and of P, per row."""
    def K(X, Y):
        return torch.exp(-((X[:, :, None] - Y[:, None, :]) ** 2)
                         / (2.0 * sigma * sigma))
    m = valid.to(E.dtype)
    n = m.sum(1).clamp(min=1.0)
    mm = m[:, :, None] * m[:, None, :]
    kee = (K(E, E) * mm).sum((1, 2)) / (n * n)
    kpp = (K(P, P) * mm).sum((1, 2)) / (n * n)
    kep = (K(E, P) * mm).sum((1, 2)) / (n * n)
    return kee + kpp - 2.0 * kep


def set_loss_mmd(pred_nodes, packed, y_mean, y_std, device, degen_rule, sigma):
    """Drop-in for `train_c13_set.set_loss` with the square kind on MMD.

    Returns (size-weighted mean over matched pairs, n_spectra), the same
    contract as train_c13_set.set_loss.
    """
    node_idx, env_id, pk, seg, n_tot, n_env, n_pk, kind = packed
    if n_tot == 0:
        return pred_nodes.new_zeros(()), 0
    ni = torch.as_tensor(node_idx, device=device)
    ei = torch.as_tensor(env_id, device=device)
    p = pred_nodes[ni]
    summed = torch.zeros(n_tot, device=device, dtype=p.dtype).index_add(0, ei, p)
    cnt = torch.zeros(n_tot, device=device, dtype=p.dtype).index_add(
        0, ei, torch.ones_like(p))
    env = summed / cnt.clamp(min=1.0)
    pk_n = (torch.as_tensor(pk, device=device) - y_mean) / y_std

    total = env.new_zeros(())
    n_pairs = 0

    sq = kind == 0
    if sq.any():
        le = n_env[sq]
        b, w = len(le), int(le.max())
        sel_e = torch.as_tensor(np.repeat(sq, n_env), device=device)
        sel_p = torch.as_tensor(np.repeat(sq, n_pk), device=device)
        slot = torch.as_tensor(_pad_plan(le, w), device=device)
        E = _pad_rows(env[sel_e], slot, b, w)
        Pk = _pad_rows(pk_n[sel_p], slot, b, w)
        valid = _pad_rows(torch.ones(int(le.sum()), device=device), slot,
                          b, w) > 0.5
        n_t = torch.as_tensor(le, device=device, dtype=E.dtype)
        total = total + (n_t * n_t * sigma * mmd2_gauss(E, Pk, valid, sigma)).sum()
        n_pairs += int(le.sum())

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
