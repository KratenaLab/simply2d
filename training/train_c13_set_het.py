"""Set loss with an optional per-atom log-sigma (Laplace beta-NLL) on top of train_c13_set.py; with
logsig_nodes=None it computes exactly train_c13_set.set_loss.
"""
import numpy as np
import torch
import torch.nn.functional as F

from train_c13_set import (_pad_plan, _pad_rows, degenerate_cost,  # noqa: F401
                           inject_cost)


def laplace_bnll(mu, y, logsig, beta=0.5):
    """Per-element Laplace negative log-likelihood |mu-y|/sigma + log sigma --
    the L1's own likelihood -- with the beta-NLL weighting of Seitzer et al.
    (2022): each element scaled by stop-grad(sigma^beta). At beta = 0 this is
    the plain NLL, which lets the model inflate sigma on hard atoms and stop
    learning them; at beta = 1 the gradient on mu is exactly the L1's and
    sigma is fitted as a pure side-task. 0.5 is the standard compromise.
    log-sigma is clamped so an early wild estimate cannot produce inf."""
    logsig = logsig.clamp(-6.0, 4.0)
    nll = (mu - y).abs() * torch.exp(-logsig) + logsig
    if beta > 0:
        nll = nll * torch.exp(beta * logsig).detach()
    return nll


def set_loss(pred_nodes, packed, y_mean, y_std, device, degen_rule="dummy",
             logsig_nodes=None, beta=0.5):
    """L1 between the predicted and observed peak multisets, per record kind.

    HETEROSCEDASTIC OPTION. With `logsig_nodes` given, SQUARE
    spectra are still MATCHED on the means -- the monotone-sort theorem needs
    one cost function for every atom, and a per-atom sigma would break it --
    and the Laplace beta-NLL is then applied to the matched pairs, with the
    environment's sigma the geometric mean over its equivalent atoms. The
    non-square kinds run their L1 DPs unchanged (the DP returns a cost, not a
    matching, so sigma cannot be applied after the fact without backtracking).
    The mixed-batch mean therefore blends NLL (square) and L1 (non-square)
    units; documented, and the square kind is 70 % of spectra.

    SQUARE records use the monotone sort. The per-spectrum sort is ONE
    global argsort: each environment's key is offset by its spectrum index
    times a stride far wider than the normalised shift range, so the sort
    orders spectra block-wise and values within each block. Peaks arrive
    already sorted per spectrum, so the two flat vectors align element-wise.

    NON-SQUARE records go through the exact monotone DPs in
    `nonsquare_match`. They are padded into (B, M) / (B, N) matrices, which
    costs memory only for the non-square minority of the batch.

    The return is a SIZE-WEIGHTED mean over matched pairs, so switching
    `--kinds` on does not silently rescale the square term.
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
    env = summed / cnt.clamp(min=1.0)            # per-environment mean
    ls_env = None
    if logsig_nodes is not None:
        ls_env = torch.zeros(n_tot, device=device, dtype=p.dtype).index_add(
            0, ei, logsig_nodes[ni]) / cnt.clamp(min=1.0)
    segs = torch.as_tensor(seg, device=device)
    # normalised shifts sit within a few units of zero, so a 1e4 stride
    # per spectrum cannot be crossed by any real value
    order = torch.argsort(env.detach() + segs.to(env.dtype) * 1.0e4)
    env_sorted = env[order]                      # gradient flows through this
    pk_n = (torch.as_tensor(pk, device=device) - y_mean) / y_std
    ls_sorted = ls_env[order] if ls_env is not None else None

    def pair_cost(e, t, ls):
        if ls is None:
            return (e - t).abs()
        return laplace_bnll(e, t, ls, beta)

    sq = kind == 0
    if sq.all():
        return pair_cost(env_sorted, pk_n, ls_sorted).mean(), len(n_env)

    # square spectra: element-wise, no padding needed. Both flat vectors are
    # already ordered by spectrum -- the sort key's per-spectrum stride only
    # permutes WITHIN a block -- so the two masks select aligned pairs.
    keep_e = torch.as_tensor(np.repeat(sq, n_env), device=device)
    keep_p = torch.as_tensor(np.repeat(sq, n_pk), device=device)
    total = pair_cost(env_sorted[keep_e], pk_n[keep_p],
                      ls_sorted[keep_e] if ls_sorted is not None else None).sum()
    n_pairs = int(n_env[sq].sum())

    # non-square spectra: pad and run the exact DP for each kind
    for k in (1, 2):
        m = kind == k
        if not m.any():
            continue
        le, lp = n_env[m], n_pk[m]
        b, wm, wn = len(le), int(le.max()), int(lp.max())
        E = _pad_rows(env_sorted[torch.as_tensor(np.repeat(m, n_env),
                                                 device=device)],
                      torch.as_tensor(_pad_plan(le, wm), device=device), b, wm)
        P = _pad_rows(pk_n[torch.as_tensor(np.repeat(m, n_pk), device=device)],
                      torch.as_tensor(_pad_plan(lp, wn), device=device), b, wn)
        tle = torch.as_tensor(le, device=device)
        tlp = torch.as_tensor(lp, device=device)
        if k == 1:
            total = total + degenerate_cost(E, P, tle, tlp, degen_rule).sum()
            n_pairs += int((lp if degen_rule == "dummy" else le).sum())
        else:
            total = total + inject_cost(E, P, tle, tlp).sum()
            n_pairs += int(le.sum())
    return total / max(n_pairs, 1), len(n_env)
