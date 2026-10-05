"""Neural-network rungs: the restrictions of the tree ladder, imposed by architecture.

Every network maps characteristics to a forecast f(x). A restricted characteristic
j (theory sign s_j != 0) enters in oriented form z_j = s_j (x_j - 1/2), so "theory
right" always means "f non-decreasing in z_j"; s_j = 0 enters free.

    key            architecture                                          tree analogue
    N0 mlp         free feed-forward net, ReLU 32-16-8 (Gu-Kelly-Xiu      R6 free
                   2020 NN3), Adam, L1, early stopping, seed ensemble
    N1 nam         neural additive model: one sub-network per             R3 additive
                   characteristic, summed (Agarwal et al. 2021)
    N2 nam-mono    N1 with every restricted path a monotone 1-D network   R4 additive+mono
    N3 mono        constrained monotone network (Runje-Shankaranarayana   R5 mono
                   2023): |W| weights from restricted inputs and in every
                   later layer; convex, concave and saturated activations
    N3L lip-mono   Lipschitz monotone network (Nolte et al. 2023):        R5 mono
                   f = g + lam * sum_j z_j with g lam-Lipschitz in l1
    NT theme-dir   N3 on theme coordinates: monotone in theme scores u_g, T theme-dir
                   free in within-theme deviations (Lemma 4)
    NP paths+join  monotone 1-D calibrators per characteristic, joined    "paths first, join
                   by an N3 joiner (deep-lattice-network analogue)        later" (Prop. 3)
    NS soft        N0 plus a penalty on negative input gradients          B blend (soft)
                   (Sill & Abu-Mostafa 1997; Gupta et al. 2019)
    N+ relu-pos    non-negative weights + ReLU only: monotone but convex  (pitfall, toy only)

Why the guarantees hold (docs/NEURAL_NETS.md, Lemma N1): a composition of
non-decreasing maps is non-decreasing; an affine layer with non-negative weights on
the monotone coordinates is non-decreasing in them for every value of the free
inputs; every activation used here is non-decreasing. Seed ensembles are averages of
monotone functions, hence monotone (the cone is convex). The blend NB = 0.5 N3 + 0.5 N0
is not: N0 is free, so NB is a soft restriction.
No batch normalisation: a learned negative scale would break the guarantee and its
training-mode statistics couple the rows; inputs are bounded ranks anyway.

PyTorch is imported lazily so the rest of the package does not need it.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np

KEYS = ["N0 mlp", "N1 nam", "N2 nam-mono", "N3 mono", "N3L lip-mono", "NT theme-dir", "NP paths+join",
        "NS soft"]
TREE_ANALOGUE = {"N0 mlp": "R6 free", "N1 nam": "R3 additive", "N2 nam-mono": "R4 additive+mono",
                 "N3 mono": "R5 mono", "N3L lip-mono": "R5 mono", "NT theme-dir": "T theme-dir",
                 "NP paths+join": "R5 mono", "NS soft": "B blend"}
DEFAULTS = dict(hidden=(32, 16, 8), path_hidden=16, lr=1e-3, batch=4096, min_steps=40, max_epochs=100,
                patience=8, l1=1e-5, seeds=3, lip=(0.05, 0.15, 0.5), pen=10.0, val_frac=0.2, val_chunk=16384,
                threads=None, device="auto",
                verbose=False)


def _torch():
    import torch
    return torch


def _device(cfg):
    torch = _torch()
    d = cfg.get("device", "auto")
    if d == "auto":
        d = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(d)


# ====================================================================== layers
def _modules():
    """Build the torch module classes on first use (keeps torch optional)."""
    torch = _torch()
    nn = torch.nn
    F = torch.nn.functional

    def mixed_act(h):
        """Split the units in three: convex ReLU, concave -ReLU(-x) and saturated
        hard-tanh (Runje & Shankaranarayana 2023). All three are non-decreasing; the
        concave and saturated units are what lets a non-negative-weight network leave
        the class of convex functions."""
        k = h.shape[-1]
        a, b = k // 3, 2 * k // 3
        return torch.cat([F.relu(h[..., :a]), -F.relu(-h[..., a:b]), F.hardtanh(h[..., b:])], dim=-1)

    class SignedLinear(nn.Module):
        """Linear layer whose weight on input i is |w| if mono[i] = 1 and free if 0."""

        def __init__(self, n_in, n_out, mono, scale=1.0):
            super().__init__()
            self.w = nn.Parameter(torch.randn(n_out, n_in) * scale * math.sqrt(1.0 / n_in))
            self.b = nn.Parameter(torch.zeros(n_out))
            self.register_buffer("mono", torch.as_tensor(np.asarray(mono, bool)))

        def weight(self):
            return torch.where(self.mono[None, :], self.w.abs(), self.w)

        def forward(self, x):
            return x @ self.weight().T + self.b

    class MLP(nn.Module):
        def __init__(self, p, hidden):
            super().__init__()
            dims = (p,) + tuple(hidden)
            self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
            self.out = nn.Linear(dims[-1], 1)

        def forward(self, x):
            for L in self.layers:
                x = F.relu(L(x))
            return self.out(x).squeeze(-1)

        def l1(self):
            return sum(L.weight.abs().sum() for L in self.layers) + self.out.weight.abs().sum()

    class MonoMLP(nn.Module):
        """Partially monotone: non-decreasing in inputs with mono = 1, free in the rest.
        activation='mixed' (universal for monotone functions) or 'relu' (the
        convex-only pitfall)."""

        def __init__(self, p, hidden, mono, activation="mixed"):
            super().__init__()
            dims = (p,) + tuple(hidden)
            self.first = SignedLinear(p, dims[1], mono)
            self.layers = nn.ModuleList(SignedLinear(a, b, np.ones(a, bool)) for a, b in zip(dims[1:-1], dims[2:]))
            # small output weights: |W| layers start with a large, one-signed output otherwise
            self.out = SignedLinear(dims[-1], 1, np.ones(dims[-1], bool), scale=0.1)
            self.act = mixed_act if activation == "mixed" else F.relu

        def forward(self, x):
            h = self.act(self.first(x))
            for L in self.layers:
                h = self.act(L(h))
            return self.out(h).squeeze(-1)

        def l1(self):
            return sum(L.w.abs().sum() for L in [self.first, *self.layers, self.out])

    class Paths(nn.Module):
        """p one-dimensional sub-networks evaluated in one batched einsum. A path is
        monotone (|W| weights, mixed activations) where mono = 1, free (ReLU) else.
        Returns the n x p matrix of path outputs."""

        def __init__(self, p, h, mono):
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(p, h))
            self.b1 = nn.Parameter(torch.randn(p, h) * 0.5)
            self.w2 = nn.Parameter(torch.randn(p, h, h) * math.sqrt(1.0 / h))
            self.b2 = nn.Parameter(torch.zeros(p, h))
            self.w3 = nn.Parameter(torch.randn(p, h) * 0.1 * math.sqrt(1.0 / (h * p)))
            self.register_buffer("mono", torch.as_tensor(np.asarray(mono, bool)))

        def forward(self, x):
            m1, m2 = self.mono[:, None], self.mono[:, None, None]
            w1 = torch.where(m1, self.w1.abs(), self.w1)
            w2 = torch.where(m2, self.w2.abs(), self.w2)
            w3 = torch.where(m1, self.w3.abs(), self.w3)
            h = x[:, :, None] * w1[None] + self.b1[None]                       # n x p x h
            h = torch.where(m1[None], mixed_act(h), F.relu(h))
            h = torch.einsum("nph,phk->npk", h, w2) + self.b2[None]
            h = torch.where(m1[None], mixed_act(h), F.relu(h))
            return torch.einsum("nph,ph->np", h, w3)

        def l1(self):
            return self.w1.abs().sum() + self.w2.abs().sum() + self.w3.abs().sum()

    class NAM(nn.Module):
        def __init__(self, p, h, mono):
            super().__init__()
            self.paths = Paths(p, h, mono)
            self.bias = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return self.paths(x).sum(1) + self.bias

        def l1(self):
            return self.paths.l1()

    class PathsJoin(nn.Module):
        """Monotone calibrators (paths) first, a partially monotone joiner later."""

        def __init__(self, p, h, hidden, mono):
            super().__init__()
            self.paths = Paths(p, h, mono)
            self.join = MonoMLP(p, hidden, mono)

        def forward(self, x):
            return self.join(self.paths(x))

        def l1(self):
            return self.paths.l1() + self.join.l1()

    def group_sort(h):
        """MaxMin activation (Anil, Lucas & Grosse 2019): sort pairs of units.
        1-Lipschitz in the l-infinity norm and gradient-norm preserving."""
        n, k = h.shape
        g = h.view(n, k // 2, 2)
        return torch.cat([g.max(-1).values, g.min(-1).values], dim=-1)

    class LipMono(nn.Module):
        """f(x) = g(x) + lam * sum_{j monotone} x_j with g lam-Lipschitz w.r.t. the l1
        norm of the input, so |dg/dx_j| <= lam and df/dx_j >= 0 (Nolte et al. 2023).
        The bound is enforced by rescaling each of the L+1 linear maps to an operator
        norm of at most lam^(1/(L+1)): first layer l1 -> l-inf (largest |w|), hidden layers l-inf -> l-inf
        (largest row sum of |w|), output l-inf -> R (sum of |w|); MaxMin is 1-Lipschitz
        in l-inf. The product of the norms bounds the Lipschitz constant."""

        def __init__(self, p, hidden, mono, lam):
            super().__init__()
            dims = (p,) + tuple(int(2 * math.ceil(h / 2)) for h in hidden)
            self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
            self.out = nn.Linear(dims[-1], 1)
            self.lam = float(lam)
            self.c = self.lam ** (1.0 / (len(self.layers) + 1))
            self.register_buffer("mono", torch.as_tensor(np.asarray(mono, np.float32)))

        @staticmethod
        def _scale(w, norm, c):
            return w / torch.clamp(norm / c, min=1.0)

        def forward(self, x):
            h = x
            for i, L in enumerate(self.layers):
                if i == 0:
                    w = self._scale(L.weight, L.weight.abs().max(), self.c)
                else:
                    w = self._scale(L.weight, L.weight.abs().sum(1).max(), self.c)
                h = group_sort(h @ w.T + L.bias)
            wo = self._scale(self.out.weight, self.out.weight.abs().sum(), self.c)
            g = (h @ wo.T).squeeze(-1) + self.out.bias
            return g + self.lam * (x * self.mono).sum(1)

        def l1(self):
            return sum(L.weight.abs().sum() for L in self.layers)

    return dict(MLP=MLP, MonoMLP=MonoMLP, NAM=NAM, PathsJoin=PathsJoin, LipMono=LipMono)


# ====================================================================== inputs
def oriented_inputs(X, s, center=0.5):
    """z_j = s_j (x_j - center) for restricted, x_j - center for free columns; NaN -> 0
    (the median rank). Returns (Z float32, mono bool)."""
    s = np.asarray(s).astype(int)
    Z = np.array(X, np.float32, copy=True)              # float32 in place: the WRDS panel is large
    Z -= np.float32(center)
    Z *= np.where(s != 0, s, 1).astype(np.float32)
    np.nan_to_num(Z, copy=False, nan=0.0)
    return Z, s != 0


def build(key, p, mono, cfg=None):
    """Instantiate the module for a rung key on p inputs with monotone mask `mono`."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    M = _modules()
    hid, h = cfg["hidden"], cfg["path_hidden"]
    free = np.zeros(p, bool)
    if key in ("N0 mlp", "NS soft"):
        return M["MLP"](p, hid)
    if key == "N1 nam":
        return M["NAM"](p, h, free)
    if key == "N2 nam-mono":
        return M["NAM"](p, h, mono)
    if key in ("N3 mono", "NT theme-dir"):
        return M["MonoMLP"](p, hid, mono)
    if key == "N+ relu-pos":
        return M["MonoMLP"](p, hid, mono, activation="relu")
    if key == "N3L lip-mono":
        return M["LipMono"](p, hid, mono, cfg["lip"])
    if key == "NP paths+join":
        return M["PathsJoin"](p, h, hid, mono)
    raise KeyError(key)


# ====================================================================== training
def train(key, Ztr, ytr, ttr, mono, cfg=None, seed=0, floor=None):
    """Fit one network. y is standardised inside; the last `val_frac` of the
    training months is the early-stopping set (as for the trees). `floor`
    (optional, per row) imposes CT2 inside the loss: prediction = max(net, floor).
    Returns (model, y_mean, y_sd, history)."""
    torch = _torch()
    cfg = dict(DEFAULTS, **(cfg or {}))
    if cfg["threads"]:
        torch.set_num_threads(int(cfg["threads"]))
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = _device(cfg)
    ym, ysd = float(np.mean(ytr)), float(np.std(ytr) + 1e-12)
    Y = torch.as_tensor(((ytr - ym) / ysd).astype(np.float32), device=dev)
    Z = torch.as_tensor(np.asarray(Ztr, np.float32), device=dev)
    Fl = None if floor is None else torch.as_tensor(((np.asarray(floor) - ym) / ysd).astype(np.float32), device=dev)
    months = np.unique(ttr)
    cut = months[int(len(months) * (1 - cfg["val_frac"]))] if len(months) > 4 else months[-1] + 1
    fi = np.flatnonzero(ttr < cut)
    vi = np.flatnonzero(ttr >= cut)
    if len(vi) == 0:
        vi = fi
    model = build(key, Z.shape[1], mono, cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    monoidx = torch.as_tensor(np.flatnonzero(mono), device=dev)
    gen = np.random.default_rng(seed)

    def predict_rows(idx):
        out = model(Z[idx])
        return out if Fl is None else torch.maximum(out, Fl[idx])

    # at least `min_steps` Adam steps per epoch: small samples get smaller batches
    batch = int(np.clip(len(fi) // cfg["min_steps"], 128, cfg["batch"]))
    best, best_state, bad, hist = np.inf, None, 0, []
    for epoch in range(cfg["max_epochs"]):
        model.train()
        perm = gen.permutation(fi)
        for b0 in range(0, len(perm), batch):
            idx = torch.as_tensor(perm[b0:b0 + batch], device=dev)
            if key == "NS soft" and len(monoidx):
                zb = Z[idx].clone().requires_grad_(True)
                out = model(zb)
                g = torch.autograd.grad(out.sum(), zb, create_graph=True)[0][:, monoidx]
                pred = out if Fl is None else torch.maximum(out, Fl[idx])
                loss = ((pred - Y[idx]) ** 2).mean() + cfg["pen"] * (torch.relu(-g) ** 2).mean()
            else:
                loss = ((predict_rows(idx) - Y[idx]) ** 2).mean()
            if cfg["l1"]:
                loss = loss + cfg["l1"] * model.l1()          # L1 on the weights, as in GKX
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():                           # in chunks: additive nets build n x p x h tensors
            sse = 0.0
            for c0 in range(0, len(vi), cfg["val_chunk"]):
                vt = torch.as_tensor(vi[c0:c0 + cfg["val_chunk"]], device=dev)
                sse += float(((predict_rows(vt) - Y[vt]) ** 2).sum())
            v = sse / len(vi)
        hist.append(v)
        if v < best - 1e-7:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model.cpu(), ym, ysd, dict(val_mse=hist, best_epoch=int(np.argmin(hist)) + 1)


def predict(model, ym, ysd, Z, floor=None, batch=16384):
    torch = _torch()
    out = []
    with torch.no_grad():
        for b0 in range(0, len(Z), batch):
            out.append(model(torch.as_tensor(np.asarray(Z[b0:b0 + batch], np.float32))).numpy())
    f = np.concatenate(out) * ysd + ym if out else np.zeros(0)
    return f if floor is None else np.maximum(f, floor)


class NetEnsemble:
    """Seed ensemble of one rung (Gu-Kelly-Xiu average 10 seeds; we default to 3).
    An average of monotone networks is monotone."""

    def __init__(self, key, cfg=None):
        self.key, self.cfg = key, dict(DEFAULTS, **(cfg or {}))
        self.members, self.info = [], {}

    def fit(self, Ztr, ytr, ttr, mono, floor=None):
        t0 = time.time()
        self.mono = np.asarray(mono, bool)
        if self.key == "N3L lip-mono" and np.ndim(self.cfg["lip"]):
            # the Lipschitz bound lam is also the slope scale of the f = g + lam sum z
            # prior: pick it on the validation months with the first seed
            trials = [(min(train(self.key, Ztr, ytr, ttr, self.mono, dict(self.cfg, lip=l), 0, floor)[3]["val_mse"]), l)
                      for l in self.cfg["lip"]]
            self.cfg = dict(self.cfg, lip=min(trials)[1])
            self.info["lip_trials"] = trials
        for k in range(self.cfg["seeds"]):
            self.members.append(train(self.key, Ztr, ytr, ttr, self.mono, self.cfg, seed=k, floor=floor))
        self.info.update(seconds=time.time() - t0, best_epochs=[m[3]["best_epoch"] for m in self.members],
                         lip=self.cfg["lip"] if self.key == "N3L lip-mono" else None)
        return self

    def predict(self, Z, floor=None):
        return np.mean([predict(m, ym, sd, Z, floor) for m, ym, sd, _ in self.members], axis=0)

    def grad(self, Z):
        """d f / d Z for every row (average over members), for the audit."""
        torch = _torch()
        G = 0.0
        for m, ym, sd, _ in self.members:
            z = torch.as_tensor(np.asarray(Z, np.float32)).requires_grad_(True)
            g = torch.autograd.grad(m(z).sum(), z)[0].numpy() * sd
            G = G + g
        return G / len(self.members)


# ====================================================================== audit
def audit_monotone_nn(ens: NetEnsemble, Z, mono, n_grid=101, n_rows=200, seed=0):
    """Sampled grid audit of monotonicity (it can find violations, not certify their
    absence; the hard rungs are monotone by construction): for n_rows test rows
    and every monotone input j, move z_j over a grid spanning its observed range
    (others fixed) and record the largest wrong-way step, relative to the s.d. of the
    predictions, plus the most negative input gradient at the data. A
    constrained network must return ~0 (float rounding)."""
    Z = np.asarray(Z, np.float32)
    rng = np.random.default_rng(seed)
    rows = Z[rng.choice(len(Z), min(n_rows, len(Z)), replace=False)]
    sd = float(np.std(ens.predict(Z)) + 1e-18)
    out = []
    for j in np.flatnonzero(mono):
        grid = np.linspace(Z[:, j].min(), Z[:, j].max(), n_grid).astype(np.float32)
        A = np.repeat(rows, n_grid, axis=0)
        A[:, j] = np.tile(grid, len(rows))
        f = ens.predict(A).reshape(len(rows), n_grid)
        step = np.diff(f, axis=1)
        g = ens.grad(rows)[:, j]
        out.append(dict(j=int(j), worst_step_rel=float(max(0.0, -step.min()) / sd),
                        share_rows_violating=float(np.mean((step < -1e-9 * sd).any(1))),
                        min_grad=float(g.min())))
    return out


# ====================================================================== rungs for the ladder
def fit_predict_nn(Xtr, ytr, ttr, Xte, s, themes, keys=None, cfg=None, log=None):
    """Fit the requested NN rungs on raw rank characteristics (as in ladder.fit_predict)
    and predict the test rows. Returns (preds, info)."""
    from .. import restrictions as RS
    keys = keys or KEYS
    cfg = dict(DEFAULTS, **(cfg or {}))
    Ztr, mono = oriented_inputs(Xtr, s)
    Zte, _ = oriented_inputs(Xte, s)
    out, info = {}, {"timing": {}, "best_epochs": {}, "models": {}}
    for key in keys:
        if key == "NT theme-dir":
            Xc_tr = np.where(np.isnan(Xtr), np.float32(0.5), Xtr).astype(np.float32, copy=False)
            Xc_te = np.where(np.isnan(Xte), np.float32(0.5), Xte).astype(np.float32, copy=False)
            Ttr, tmono, _ = RS.theme_coordinates(Xc_tr, s, themes)
            Tte, _, _ = RS.theme_coordinates(Xc_te, s, themes)
            A_tr, A_te, m = np.nan_to_num(Ttr).astype(np.float32), np.nan_to_num(Tte).astype(np.float32), tmono == 1
        else:
            A_tr, A_te, m = Ztr, Zte, mono
        ens = NetEnsemble(key, cfg).fit(A_tr, ytr, ttr, m)
        out[key] = ens.predict(A_te)
        info["timing"][key] = ens.info["seconds"]
        info["best_epochs"][key] = ens.info["best_epochs"]
        info["models"][key] = (ens, m)
        if log:
            print(f"    {key:14s} {ens.info['seconds']:6.1f}s epochs {ens.info['best_epochs']}", file=log, flush=True)
    return out, info
