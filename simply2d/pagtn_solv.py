"""The SGNN 2022 architecture (PAGTN) behind the GraphGPS call signature, for the architecture control of SI S5
(train_c13_gps_het.py --arch pagtn): same recipe, store, split, solvent input and schedule as the GraphGPS runs.
PAGTN is imported from pagtn.py; the solvent class enters as a learned per-atom embedding appended to the features
(row 0, "unknown", held at zero). The model runs in fp32 under the trainer's bf16 autocast.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

from pagtn import NODE_DIM, PAGTN  # noqa: E402

from graphgps_het import N_SOLVENTS  # noqa: E402

SOLV_DIM = 16


class PagtnSolv(nn.Module):
    def __init__(self, hid=256, heads=5, depth=5, pred_hid=512, solvent=False):
        super().__init__()
        self.use_solvent = bool(solvent)
        extra = SOLV_DIM if self.use_solvent else 0
        self.net = PAGTN(node_dim=NODE_DIM + extra, hid=hid, heads=heads, depth=depth,
                         pred_hid=pred_hid)
        if self.use_solvent:
            self.solv_emb = nn.Embedding(N_SOLVENTS, SOLV_DIM)
            nn.init.zeros_(self.solv_emb.weight)

    def forward(self, nf, rwse, src, dst, ef, slot, batch, spd_idx, pad_mask, B, N,
                return_sigma=False, solvent=None, **_):
        assert not return_sigma, "PAGTN has no sigma head"
        with torch.autocast("cuda", enabled=False):
            x = nf.float()
            if self.use_solvent:
                s = solvent if solvent is not None else torch.zeros(B, dtype=torch.long, device=x.device)
                se = self.solv_emb(s) * (s > 0).unsqueeze(-1).float()
                x = torch.cat([x, se[batch]], 1)
            return self.net(x, src, dst, ef.float(), batch, B)
