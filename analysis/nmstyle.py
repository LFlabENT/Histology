"""Frontiers figure layout, vector artwork and print-resolution RGB images."""

import os, sys, json
from pathlib import Path
from paths import ROOT, T, N, FIG, SENSITIVITY

os.chdir(ROOT)
FIG.mkdir(parents=True, exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib import font_manager as fm, colors as mc, ticker as mt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.text import Text

if os.environ.get("ARIAL_DIR"):
    for file in Path(os.environ["ARIAL_DIR"]).glob("*.ttf"):
        fm.fontManager.addfont(str(file))
fm.findfont("Arial", fallback_to_default=False)
import matplotlib._mathtext as _mt

_mt.SHRINK_FACTOR = 0.92
W = 180.0
DPI = int(os.environ.get("FIGDPI", 600))
INK, SUB, AX, GRID, NEUT = "#1A1A1A", "#5B6168", "#3A3F45", "#E4E7EA", "#C3C9CF"
MEAS, PRED, EPI, BAND, REST = (
    "#1F5F95",
    "#D9642C",
    "#1E9282",
    "#DEAA3C",
    "#E6E9EC",
)  # EPI/BAND stepped to pass the dataviz lightness and chroma checks
BLUES = mc.LinearSegmentedColormap.from_list(
    "b", ["#F3F6F9", "#CBDCEA", "#8DB6D4", "#4583B2", "#1B5082", "#0C2D52"]
)
DIV = mc.LinearSegmentedColormap.from_list(
    "d", ["#B4501F", "#E9A27F", "#F4F4F4", "#8DB6D4", "#1B5082"]
)
COMP = mc.ListedColormap([REST, BAND, EPI])
plt.rcParams.update(
    {
        "font.family": "Arial",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 6,
        "axes.labelsize": 6.5,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "axes.titlesize": 6.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": AX,
        "ytick.color": AX,
        "axes.edgecolor": AX,
        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
        "axes.labelpad": 2.2,
        "lines.linewidth": 1,
        "legend.frameon": False,
        "legend.fontsize": 6,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.5,
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
    }
)


def canvas(h):
    assert h <= 170
    f = plt.figure(figsize=(W / 25.4, h / 25.4))
    f.mm = h
    return f


def ax(f, x, y, w, h, off=False, grid=None):
    a = f.add_axes([x / W, 1 - (y + h) / f.mm, w / W, h / f.mm])
    a.set_axisbelow(True)
    a.patch.set_alpha(0)
    if grid:
        a.grid(axis=grid, color=GRID, lw=0.4)
    if off:
        a.axis("off")
    return a


def txt(f, x, y, s, **k):
    return f.text(
        x / W,
        1 - y / f.mm,
        s,
        **{**dict(ha="left", va="center", fontsize=6, color=INK), **k},
    )


def letter(f, x, y, s, t=None):
    txt(f, x, y, s.upper(), fontsize=10.0, weight="bold")
    if t:
        txt(f, x + 4.8, y, t, fontsize=8.6, weight="bold")


def rule(f, x, y, u, v, **k):
    f.add_artist(
        Line2D(
            [x / W, u / W],
            [1 - y / f.mm, 1 - v / f.mm],
            transform=f.transFigure,
            **{**dict(lw=0.5, color=NEUT), **k},
        )
    )


def arrow(f, x, y, u, v, **k):
    f.add_artist(
        FancyArrowPatch(
            (x / W, 1 - y / f.mm),
            (u / W, 1 - v / f.mm),
            arrowstyle="-|>",
            mutation_scale=6,
            transform=f.transFigure,
            shrinkA=0,
            shrinkB=0,
            **{**dict(lw=0.7, color=SUB), **k},
        )
    )


def box(f, x, y, w, h, fc, ec="none", r=1.2, **k):
    f.add_artist(
        FancyBboxPatch(
            (x + r, f.mm - y - h + r),
            w - 2 * r,
            h - 2 * r,
            boxstyle=f"round,pad={r},rounding_size={r}",
            fc=fc,
            ec=ec,
            lw=0.5,
            transform=matplotlib.transforms.Affine2D().scale(1 / W, 1 / f.mm)
            + f.transFigure,
            zorder=-5,
            **k,
        )
    )


def key(f, x, y, items, step=None, size=6):
    for i, (lab, c, m, fill) in enumerate(items):
        u = x + (sum(step[:i]) if isinstance(step, (list, tuple)) else (step or 0) * i)
        if m == "s!":
            f.add_artist(
                Rectangle(
                    (u / W, 1 - (y + 1.1) / f.mm),
                    2.8 / W,
                    2.2 / f.mm,
                    fc=c,
                    ec="none",
                    transform=f.transFigure,
                )
            )
        elif m == "-":
            rule(f, u, y, u + 3.4, y, lw=1.2, color=c)
        else:
            f.add_artist(
                Line2D(
                    [(u + 1.4) / W],
                    [1 - y / f.mm],
                    marker=m,
                    ms=3.4,
                    mfc=c if fill else "white",
                    mec=c,
                    mew=0.8,
                    lw=0,
                    transform=f.transFigure,
                )
            )
        txt(f, u + (4.4 if m == "-" else 3.9), y, lab, fontsize=size)


def forest(a, p, lo, hi, y, c, m="o", fill=True, ms=3.4):
    a.plot([lo, hi], [y, y], color=c, lw=0.9, solid_capstyle="butt", zorder=3)
    a.plot([p], [y], m, ms=ms, mfc=c if fill else "white", mec=c, mew=0.8, zorder=4)


def hexes(a, xy, v, cmap=BLUES, lim=(0, 1), pitch=100, sq=False, bar=None, window=None):
    if sq:
        o = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * pitch * 0.505
    else:
        t = np.deg2rad(np.arange(6) * 60 + 30)
        o = np.c_[np.cos(t), np.sin(t)] * pitch / np.sqrt(3) * 1.03
    pc = PolyCollection(
        xy[:, None, :] + o[None],
        array=np.asarray(v, float),
        cmap=cmap,
        norm=mc.Normalize(*lim),
        edgecolors="none",
        rasterized=True,
        antialiased=False,
    )
    a.add_collection(pc)
    if window is None:
        lo, hi = xy.min(0) - pitch, xy.max(0) + pitch
    else:
        lo, hi = (
            np.array(window[:2]) - window[2] / 2,
            np.array(window[:2]) + window[2] / 2,
        )
    a.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]), aspect="equal")
    a.axis("off")
    if bar:
        a.plot(
            [lo[0], lo[0] + bar],
            [hi[1] + (hi[1] - lo[1]) * 0.02] * 2,
            color=INK,
            lw=1.2,
            clip_on=False,
            solid_capstyle="butt",
        )
    return pc


def cbar(f, x, y, w, h, cmap, ticks, labs, title=None, vertical=False):
    a = ax(f, x, y, w, h)
    g = np.linspace(0, 1, 256)
    a.imshow(
        g[::-1, None] if vertical else g[None],
        cmap=cmap,
        aspect="auto",
        extent=(0, 1, 0, 1),
    )
    [s.set_visible(False) for s in a.spines.values()]
    if vertical:
        a.set(xticks=[], yticks=ticks, yticklabels=labs)
        a.yaxis.tick_right()
    else:
        a.set(yticks=[], xticks=ticks, xticklabels=labs)
    a.tick_params(length=0, labelsize=5.5, pad=1.5)
    if title:
        txt(f, x if not vertical else x - 0.5, y - 2, title, fontsize=5.5, color=SUB)


def save(f, name):
    from frontiers_layout import export_figure

    export_figure(f, name, FIG, DPI)


def representative():
    t = pd.read_csv(T / "expression_scores.csv.gz")
    t = t[(t.model == "context") & (t.kind == "program") & (t.donor == t.fold)]
    z = t.pivot(index="section", columns="name", values="pearson")[
        ["Epithelium", "CD8_effector"]
    ]
    s = (z - z.median()).abs().sum(1).idxmin()
    return s, t.loc[t.section == s, "fold"].iloc[0], z.loc[s]


if __name__ == "__main__":
    M = np.array(
        [
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ]
    )
    L = np.array(
        [
            [0.2104542553, 0.793617785, -0.0040720468],
            [1.9779984951, -2.428592205, 0.4505937099],
            [0.0259040371, 0.7827717662, -0.808675766],
        ]
    )
    CV = dict(
        normal=np.eye(3),
        protan=[
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        deutan=[
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.01182, 0.04294, 0.968881],
        ],
        tritan=[
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.3039],
        ],
    )
    lin = lambda h: np.where(
        (c := np.array(mc.to_rgb(h))) <= 0.04045,
        c / 12.92,
        ((c + 0.055) / 1.055) ** 2.4,
    )
    P = [MEAS, PRED, EPI, BAND]
    for k, C in CV.items():
        Q = [L @ np.cbrt(M @ np.clip(np.array(C) @ lin(h), 0, 1)) * 100 for h in P]
        print(
            k,
            {
                f"{i}-{j}": round(float(np.linalg.norm(Q[i] - Q[j])), 1)
                for i in range(4)
                for j in range(i)
            },
        )
    print(
        "contrast on white",
        [round(1.05 / (lin(h) @ [0.2126, 0.7152, 0.0722] + 0.05), 2) for h in P],
    )
