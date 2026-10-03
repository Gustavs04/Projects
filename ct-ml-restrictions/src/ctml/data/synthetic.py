"""Synthetic stock panels with a *known* conditional mean, for the Monte Carlo.

Characteristics are generated already theory-oriented (z_j = s_j (x_j - 1/2), so
that "theory is right" means "z_j raises expected returns") with the JKP-like
structure that oriented characteristics within a theme are positively
correlated. Raw ranks are x_j = 1/2 + s_j z_j. Characteristics are persistent
over time (AR(1) in the latent Gaussian), ranked within month.

Data-generating processes for the true conditional mean m(x):
  additive  every partial effect has the theory sign (m in C_partial and C_marginal)
  hedge     theme score plus within-theme spreads: one measure per theme has a
            negative partial effect, all marginal (sort) effects positive
            (m in C_marginal, not in C_partial)
  interact  theme effects scaled by (1 + k * size score): effects reverse for
            the smallest stocks (m in C_marginal, not in C_partial)
  size      like 'additive' (every partial effect has the theory sign) but the
            'size' theme is weak and, through its negative correlation with
            momentum, quality and low risk (JKP calibration), its *marginal* sort
            effect is negative (m in C_partial, not in C_marginal) - the reverse
            of 'hedge'
  weak      like 'size' but the size premium is just large enough for its sort
            to keep the theory sign (m in both cones, with a thin margin): the
            case where a free model can get a correct-but-weak sort backwards
  wrong     like 'additive' but one whole theme has the opposite sign to
            theory, partially *and* marginally (m in neither)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SimConfig:
    n_stocks: int = 1000
    n_themes: int = 6
    per_theme: int = 4
    rho_within: float = 0.6
    rho_between: float = 0.15
    persistence: float = 0.9
    snr: float = 0.01               # cross-sectional R^2 of the true conditional mean
    dgp: str = "additive"
    between: str = "jkp"            # 'jkp' calibrated theme correlations or 'const'
    seed: int = 0

    @property
    def p(self) -> int:
        return self.n_themes * self.per_theme


# Correlations of the signed JKP theme returns (US, 1972-2024, capped value
# weights) for value, momentum, quality, investment, low risk and size. Under
# idiosyncratic-dominated returns the correlation of two characteristic-sorted
# long-short portfolios approximates the cross-sectional correlation of the
# characteristics, so these calibrate the between-theme correlations.
JKP_THEMES = ["value", "momentum", "quality", "investment", "low_risk", "size"]
JKP_THEME_CORR = np.array([
    [1.00, -0.27, -0.25, 0.83, 0.74, -0.02],
    [-0.27, 1.00, 0.22, -0.02, 0.16, -0.40],
    [-0.25, 0.22, 1.00, -0.39, 0.03, -0.30],
    [0.83, -0.02, -0.39, 1.00, 0.70, 0.01],
    [0.74, 0.16, 0.03, 0.70, 1.00, -0.41],
    [-0.02, -0.40, -0.30, 0.01, -0.41, 1.00]])
# heterogeneous theme strengths, chosen so that the truth of the additive, hedge and
# interact DGPs has positive marginal (sort) effects for every characteristic
JKP_THEME_LOADING = np.array([0.5, 1.0, 0.7, 0.35, 0.3, 0.9])


def _corr(cfg: SimConfig) -> np.ndarray:
    th = np.repeat(np.arange(cfg.n_themes), cfg.per_theme)
    if cfg.between == "jkp" and cfg.n_themes == 6:
        B = cfg.rho_within * JKP_THEME_CORR[th][:, th]
    else:
        B = np.full((cfg.p, cfg.p), cfg.rho_between)
    C = np.where(th[:, None] == th[None, :], cfg.rho_within, B)
    np.fill_diagonal(C, 1.0)
    w, V = np.linalg.eigh(C)                              # guard positive definiteness
    C = (V * np.maximum(w, 1e-3)) @ V.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def _ranks(Z: np.ndarray) -> np.ndarray:
    n = Z.shape[0]
    return (np.argsort(np.argsort(Z, axis=0, kind="mergesort"), axis=0, kind="mergesort") + 0.5) / n


class Simulator:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        r = np.random.default_rng(cfg.seed)
        self.rng = r
        p = cfg.p
        self.themes = np.repeat([f"t{g}" for g in range(cfg.n_themes)], cfg.per_theme)
        self.s = r.choice([-1, 1], p)                       # theory signs (raw-x orientation)
        self.L = np.linalg.cholesky(_corr(cfg))
        self.shape = r.integers(0, 3, p)                    # 0 linear, 1 convex tail, 2 S-shape
        th_idx = np.repeat(np.arange(cfg.n_themes), cfg.per_theme)
        self.a = (JKP_THEME_LOADING.copy() if cfg.n_themes == 6 else r.uniform(0.1, 1.0, cfg.n_themes))
        if cfg.dgp == "size":
            self.a[-1] = 0.1                                # weak size premium: sort sign flips
        if cfg.dgp == "weak":
            self.a[-1] = 0.7                                # weak size premium: sort sign barely right
        self.beta = self.a[th_idx] * r.uniform(0.5, 1.5, p)
        self.size_col = (cfg.n_themes - 1) * cfg.per_theme  # first measure of the last theme ('size')
        self.flip = np.zeros(p, bool)
        if cfg.dgp == "wrong":
            # a whole theme has the opposite sign to theory (cf. the JKP size and
            # trading-friction factors whose pre-1990 sign disagrees with the papers):
            # flipping isolated measures is not enough - their theme-mates' positive
            # correlation keeps the *marginal* sign right
            self.flip[self.themes == f"t{cfg.n_themes - 1}"] = True
            self.beta[self.flip] *= 3.0          # large enough to flip the marginal sign for every seed

    # ----------------------------------------------------------- truth
    @staticmethod
    def _h(z, k):
        return (z, z + 4 * z ** 3, np.tanh(5 * z) / 2)[k]

    def mean_fn(self, Zo: np.ndarray) -> np.ndarray:
        """True (unscaled) conditional mean from oriented characteristics."""
        cfg = self.cfg
        if cfg.dgp in ("additive", "wrong", "size", "weak"):
            sign = np.where(self.flip, -1.0, 1.0)
            return sum(sign[j] * self.beta[j] * self._h(Zo[:, j], self.shape[j]) for j in range(cfg.p))
        U = np.column_stack([Zo[:, self.themes == f"t{g}"].mean(1) for g in range(cfg.n_themes)])
        if cfg.dgp == "hedge":
            # non-linear (monotone) theme effects, linear within-theme spreads
            m = sum(self.a[g] * self._h(U[:, g], 1 + g % 2) * 2 for g in range(cfg.n_themes))
            for g in range(cfg.n_themes):
                j1, j2 = g * cfg.per_theme, g * cfg.per_theme + 1
                m += 0.9 * self.a[g] * (Zo[:, j1] - Zo[:, j2])
            return m
        if cfg.dgp == "interact":
            size = Zo[:, self.size_col]                     # in (-1/2, 1/2)
            Uh = np.column_stack([self._h(U[:, g], g % 3) for g in range(cfg.n_themes)])
            return (Uh @ self.a) * (1 + 3.0 * size)
        raise ValueError(cfg.dgp)

    # ----------------------------------------------------------- panel
    def panel(self, n_months: int, burn: int = 24):
        """Returns X (raw ranks, T*N x p), y, m, month index, and oriented Zo."""
        cfg = self.cfg
        n, p = cfg.n_stocks, cfg.p
        r = self.rng
        G = r.standard_normal((n, p)) @ self.L.T
        phi = cfg.persistence
        Xs, ys, ms, ts = [], [], [], []
        scale = None
        for t in range(n_months + burn):
            G = phi * G + np.sqrt(1 - phi ** 2) * (r.standard_normal((n, p)) @ self.L.T)
            if t < burn:
                continue
            Zo = _ranks(G) - 0.5                                # oriented, centred ranks
            m = self.mean_fn(Zo)
            m = m - m.mean()
            if scale is None:                                  # fix the scale once
                scale = np.sqrt(cfg.snr) / m.std()
            m = m * scale
            y = m + np.sqrt(1 - cfg.snr) * r.standard_normal(n)
            Xs.append(0.5 + self.s * Zo)
            ys.append(y)
            ms.append(m)
            ts.append(np.full(n, t - burn))
        return (np.vstack(Xs).astype(np.float32), np.concatenate(ys), np.concatenate(ms),
                np.concatenate(ts))
