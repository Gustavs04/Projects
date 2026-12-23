"""Neural SDFs trained on the maximum-Sharpe loss, with theory entering in three ways.

free      : weights f(x; theta) learned from scratch
anchored  : c * theory + f(x; theta), the network starts at zero and learns only what theory misses (residual learning)
pretrained: the network is first taught to reproduce the theory portfolio, then fine-tuned on returns (transfer learning)

Loss for month t: (1 - R_t)^2 with R_t = c z_t + (1/N_t) sum_i f(x_it) r_it. All three variants use the same architecture,
optimiser, validation months and stopping rule."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class MLP(nn.Module):
    """Gu, Kelly and Xiu (2020) type network; every stock is scored on its own."""

    def __init__(self, K, hidden=(32, 16, 8), drop=0.0):
        super().__init__()
        L, a = [], K
        for h in hidden:
            L += [nn.Linear(a, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(drop)]
            a = h
        self.body = nn.Sequential(*L)
        self.out = nn.Linear(a, 1)

    def forward(self, X, mask):
        return self.out(self.body(X)).squeeze(-1)


class Transformer(nn.Module):
    """Kelly, Kuznetsov, Malamud and Xu (2025) type portfolio transformer: stocks attend to each other within a month,
    so the weight of one stock may depend on the characteristics of all others."""

    def __init__(self, K, d=32, heads=2, blocks=1, drop=0.0):
        super().__init__()
        self.emb = nn.Linear(K, d)
        self.blocks = nn.ModuleList([nn.ModuleDict(dict(
            n1=nn.LayerNorm(d), q=nn.Linear(d, d, bias=False), k=nn.Linear(d, d, bias=False), v=nn.Linear(d, d, bias=False),
            o=nn.Linear(d, d), n2=nn.LayerNorm(d), f=nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))))
            for _ in range(blocks)])
        self.h = heads
        self.out = nn.Linear(d, 1)

    def forward(self, X, mask):
        T, N, _ = X.shape
        x = self.emb(X)
        am = mask[:, None, None, :].expand(T, self.h, N, N)
        for b in self.blocks:
            y = b["n1"](x)
            q, k, v = (b[j](y).view(T, N, self.h, -1).transpose(1, 2) for j in ("q", "k", "v"))
            a = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=am)
            x = x + b["o"](a.transpose(1, 2).reshape(T, N, -1))
            x = x + b["f"](b["n2"](x))
        return self.out(x).squeeze(-1)


def leverage(months, score):
    """Cross-sectional standard deviation of the theory score. Returns are multiplied and scores divided by it, so that a
    signal of size one gives a portfolio of size one and all three variants start on the right scale."""
    return float(np.mean([score(m["X"]).std() for m in months]))


def pad(months, score, lev):
    """Stack months to tensors X (T, N, K), r (T, N) times lev, mask, s (theory score divided by lev)."""
    N = max(len(m["r"]) for m in months)
    K = months[0]["X"].shape[1]
    X = np.zeros((len(months), N, K), np.float32)
    r = np.zeros((len(months), N), np.float32); M = np.zeros((len(months), N), bool); s = np.zeros((len(months), N), np.float32)
    for t, m in enumerate(months):
        n = len(m["r"])
        X[t, :n], r[t, :n], M[t, :n] = m["X"], m["r"] * lev, True
        s[t, :n] = score(m["X"]) / lev
    return [torch.from_numpy(a).to(DEV) for a in (X, r, M, s)]


def port(w, r, M):
    """Dollar-neutral portfolio return: weights are demeaned across stocks."""
    n = M.sum(1)
    w = torch.where(M, w, 0.0)
    w = w - torch.where(M, (w.sum(1) / n)[:, None], 0.0)
    return (w * r).sum(1) / n


def train(make, data, val, mode, seed=0, lr=3e-3, wd=1e-3, epochs=150, patience=20, batch=24, pre_epochs=60, sub=None):
    """data: (X, r, M, s) of the whole estimation window; the last `val` months decide when to stop.
    s must be scaled so that the theory portfolio z_t has unit standard deviation in the window.
    sub: train on a random subset of this many stocks per step (keeps attention affordable); validation uses all stocks."""
    torch.manual_seed(seed)
    X, r, M, s = data
    T = len(X); tr = T - val
    with torch.no_grad():
        z = port(s, r, M)
        c0 = max(float(z[:tr].mean() / (z[:tr] ** 2).mean()), 0.0)
    net = make().to(DEV)
    if mode == "anchored":
        nn.init.zeros_(net.out.weight); nn.init.zeros_(net.out.bias)
    c = nn.Parameter(torch.tensor(c0, device=DEV)) if mode == "anchored" else torch.tensor(0.0, device=DEV)
    g = torch.Generator().manual_seed(seed)
    def draw(idx):
        if sub is None or sub >= X.shape[1]:
            return X[idx], r[idx], M[idx], s[idx]
        j = torch.randperm(X.shape[1], generator=g)[:sub].to(DEV)
        return X[idx][:, j], r[idx][:, j], M[idx][:, j], s[idx][:, j]

    if mode == "pretrained":
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        for _ in range(pre_epochs):
            for b in torch.randperm(tr, generator=g).to(DEV).split(batch):
                A, _, m, th = draw(b)
                e = (net(A, m) - c0 * th)[m] / (c0 * th[m].std() + 1e-8)
                opt.zero_grad(); (e ** 2).mean().backward(); opt.step()

    def loss(idx, full=False):
        A, y, m, th = (X[idx], r[idx], M[idx], s[idx]) if full else draw(idx)
        return ((1 - c * port(th, y, m) - port(net(A, m), y, m)) ** 2).mean()

    par = [dict(params=net.parameters(), weight_decay=wd)] + ([dict(params=[c], weight_decay=0.0)] if mode == "anchored" else [])
    opt = torch.optim.AdamW(par, lr=lr)
    vi = torch.arange(tr, T, device=DEV)

    def evaluate():
        net.eval()
        with torch.no_grad():
            v = float(loss(vi, full=True))
        net.train()
        return v
    best, state, cb, bad, ep = evaluate(), copy.deepcopy(net.state_dict()), float(c.detach()), 0, 0
    if mode == "free":                    # an untrained network is not a candidate
        best = np.inf
    for e in range(epochs):
        for b in torch.randperm(tr, generator=g).to(DEV).split(batch):
            opt.zero_grad(); l = loss(b); l.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        v = evaluate()
        if v < best - 1e-5:
            best, state, cb, bad, ep = v, copy.deepcopy(net.state_dict()), float(c.detach()), 0, e + 1
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state); net.eval()
    return net, cb, dict(val_loss=best, stopped=ep, c=cb, c0=c0)
