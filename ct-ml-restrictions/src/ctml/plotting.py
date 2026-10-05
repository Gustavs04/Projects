"""Figure style and a dependency-free tree renderer (no graphviz needed).

Palette: the validated categorical order from the dataviz reference palette
(blue, orange, aqua, yellow, magenta, green, violet, red), hairline solid grids,
2px lines, one y-axis per panel, diverging blue<->red around a gray midpoint.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list(
    "bluegrayred", ["#104281", "#3987e5", "#cde2fb", "#f0efec", "#f6c9c8", "#e66767", "#a32a2a"])
SEQ = LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlecolor": INK,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "legend.frameon": False,
        "legend.fontsize": 8, "font.family": "DejaVu Sans", "figure.dpi": 110,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    })


def save(fig, path, dpi: int = 160):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ tree drawing


def lgbm_tree_struct(model, tree_index: int = 0, feature_names=None):
    """Nested dict for one LightGBM tree."""
    info = model.booster_.dump_model()["tree_info"][tree_index]["tree_structure"]

    def rec(n):
        if "leaf_value" in n:
            return {"leaf": True, "value": n["leaf_value"], "count": n.get("leaf_count", None)}
        f = n["split_feature"]
        name = feature_names[f] if feature_names else f"x{f}"
        return {"leaf": False, "feature": name, "threshold": n["threshold"],
                "left": rec(n["left_child"]), "right": rec(n["right_child"])}
    return rec(info)


def xgb_tree_struct(model, tree_index: int = 0, feature_names=None):
    df = model.get_booster().trees_to_dataframe()
    df = df[df.Tree == tree_index].set_index("ID")

    def rec(i):
        r = df.loc[i]
        if r.Feature == "Leaf":
            return {"leaf": True, "value": r.Gain, "count": r.Cover}
        j = int(str(r.Feature).lstrip("f")) if str(r.Feature).startswith("f") else r.Feature
        name = feature_names[j] if (feature_names and isinstance(j, int)) else str(r.Feature)
        return {"leaf": False, "feature": name, "threshold": r.Split, "left": rec(r.Yes), "right": rec(r.No)}
    return rec(df.index[0])


def draw_tree(ax, tree: dict, title: str = "", value_fmt="{:+.3f}", cmap=DIVERGING, vlim=None,
              highlight: str | None = None):
    """Draw a binary tree with leaves coloured by their value (diverging map)."""
    leaves = []

    def collect(n):
        if n["leaf"]:
            leaves.append(n["value"])
        else:
            collect(n["left"])
            collect(n["right"])
    collect(tree)
    vmax = vlim or (max(abs(v) for v in leaves) or 1.0)

    def width(n):
        return 1 if n["leaf"] else width(n["left"]) + width(n["right"])

    def depth(n):
        return 0 if n["leaf"] else 1 + max(depth(n["left"]), depth(n["right"]))
    D = depth(tree)
    pos = {}
    xcur = [0.0]

    def layout(n, d):
        if n["leaf"]:
            x = xcur[0]
            xcur[0] += 1
        else:
            xl = layout(n["left"], d + 1)
            xr = layout(n["right"], d + 1)
            x = (xl + xr) / 2
        pos[id(n)] = (x, -d)
        return x
    layout(tree, 0)
    W = width(tree)

    def draw(n):
        x, y = pos[id(n)]
        if n["leaf"]:
            v = n["value"]
            c = cmap(0.5 + 0.5 * np.clip(v / vmax, -1, 1))
            ax.add_patch(plt.Rectangle((x - 0.42, y - 0.28), 0.84, 0.56, color=c, ec="none", zorder=3))
            lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
            ax.text(x, y, value_fmt.format(v), ha="center", va="center", fontsize=7.5,
                    color="white" if lum < 0.55 else INK, zorder=4)
        else:
            for child, lab in ((n["left"], "≤"), (n["right"], ">")):
                cx, cy = pos[id(child)]
                ax.plot([x, cx], [y - 0.25, cy + 0.3], color=AXIS, lw=1.0, zorder=1)
            hl = highlight is not None and n["feature"] == highlight
            ax.text(x, y, f"{n['feature']}\n≤ {n['threshold']:.2f}?", ha="center", va="center", fontsize=7.5,
                    color=INK, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec="#eb6834" if hl else AXIS,
                              lw=1.4 if hl else 0.8))
            draw(n["left"])
            draw(n["right"])
    draw(tree)
    ax.set_xlim(-0.7, W - 0.3)
    ax.set_ylim(-D - 0.6, 0.6)
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left")
