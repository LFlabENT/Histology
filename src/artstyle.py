"""Fixed 190 mm artboard, 600 dpi raster and embedded Arial PDF."""

import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm, colors as mc, ticker as mt
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np, pandas as pd
from pathlib import Path
import json, subprocess
from PIL import Image
import pymupdf

F = Path("results/publication")
F.mkdir(exist_ok=True, parents=True)
for suf in ["", "_Bold", "_Italic", "_Bold_Italic"]:
    p = Path(os.environ.get("ARIAL_DIR", "/usr/share/fonts/truetype/msttcorefonts")) / (
        "Arial" + suf + ".ttf"
    )
    if p.exists():
        fm.fontManager.addfont(str(p))
fm.findfont("Arial", fallback_to_default=False)
ink = "#383746"
dark = "#5D527D"
violet = "#8D83B8"
lilac = "#B7AED3"
pale = "#CFC8E1"
silver = "#A8ADB6"
grid = "#D4D7DE"
ice = "#ECEBF1"
graphite = "#4C4D5B"
tones = [dark, violet, "#777E90", lilac, graphite]
cmap = mc.LinearSegmentedColormap.from_list(
    "aural", ["#F3F2F8", "#D1CBE3", "#AFA5CF", "#8175AD", "#53486E"]
)
plt.rcParams.update(
    {
        "font.family": "Arial",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7,
        "axes.labelsize": 7.2,
        "axes.titlesize": 8,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "text.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "axes.edgecolor": graphite,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.pad": 2.3,
        "ytick.major.pad": 2.3,
        "axes.labelpad": 2.8,
        "lines.linewidth": 1.05,
        "lines.markersize": 3.3,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.3,
        "legend.borderaxespad": 0.3,
        "axes.unicode_minus": True,
        "savefig.bbox": None,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.dpi": 120,
    }
)


def canvas(h):
    fig = plt.figure(figsize=(190 / 25.4, h / 25.4))
    fig.mm = h
    return fig


def pos(f, x, y, w, h):
    return [x / 190, 1 - (y + h) / f.mm, w / 190, h / f.mm]


def panel(f, x, y, w, h, g="y"):
    ax = f.add_axes(pos(f, x, y, w, h))
    ax.set_axisbelow(True)
    if g:
        ax.grid(axis=g, color=grid, linewidth=0.38, alpha=0.76)
    return ax


def txt(f, x, y, s, **kw):
    opts = dict(ha="left", va="center", fontsize=7, color=ink)
    opts.update(kw)
    return f.text(x / 190, 1 - y / f.mm, s, **opts)


def title(f, x, y, k, name):
    txt(f, x, y, k, fontsize=9, weight="bold", color="#24212C")
    txt(f, x + 5.1, y, name, fontsize=8, weight="bold")


def key(f, labels, colors, x, y, step, symbols=None, ls=None, fills=None):
    if fills is None:
        fills = [False] * len(labels)
    if ls is None:
        ls = ["-"] * len(labels)
    if symbols is None:
        symbols = ["o"] * len(labels)
    for i, (label, c, m, l) in enumerate(zip(labels, colors, symbols, ls)):
        xx = x + step * i
        f.add_artist(
            Line2D(
                [(xx + v) / 190 for v in (0, 2.6, 5.2)],
                [1 - y / f.mm] * 3,
                marker=m,
                markevery=[1],
                lw=1.05,
                ms=3.2,
                ls=l,
                mec=c,
                mfc=c if fills[i] else "white",
                mew=0.8,
                color=c,
                transform=f.transFigure,
            )
        )
        txt(f, xx + 6.7, y, label, fontsize=6.6)


def forest(ax, point, low, high, y, c=dark, marker="o", fill=True):
    ax.errorbar(
        point,
        y,
        xerr=[[point - low], [high - point]],
        fmt=marker,
        ms=3.5,
        mfc=c if fill else "white",
        mec=c,
        mew=0.8,
        ecolor=c,
        elinewidth=0.88,
        capsize=1.6,
        capthick=0.7,
        zorder=4,
    )


def save(f, name):
    f.canvas.draw()
    for t in f.findobj(Text):
        if (
            t.get_visible()
            and t.get_text()
            and not (
                6 <= t.get_fontsize() <= 8.51
                or (
                    t.get_fontsize() == 9
                    and len(t.get_text()) == 1
                    and t.get_text().islower()
                    and t.get_weight() == "bold"
                )
            )
        ):
            raise ValueError((t.get_text(), t.get_fontsize()))
    pdf = F / (name + ".pdf")
    png = F / (name + ".png")
    f.savefig(pdf, dpi=600)
    f.savefig(png, dpi=600)
    plt.close(f)
    with pymupdf.open(pdf) as doc:
        p = doc[0]
        width = p.rect.width * 25.4 / 72
        spans = [
            s
            for b in p.get_text("dict")["blocks"]
            for l in b.get("lines", [])
            for s in l["spans"]
            if s["text"].strip()
        ]
        fonts = set(s["font"] for s in spans)
        sizes = set(round(s["size"], 2) for s in spans)
        assert abs(width - 190) < 0.01 and all("Arial" in n for n in fonts), (
            width,
            fonts,
        )
        assert min(sizes) >= 5.99 and max(sizes) <= 9.01
        for s in spans:
            if s["size"] > 8.52:
                assert (
                    s["text"].strip().islower()
                    and len(s["text"].strip()) == 1
                    and "Bold" in s["font"]
                )
        margins = [
            min(s["bbox"][0] for s in spans),
            min(s["bbox"][1] for s in spans),
            p.rect.width - max(s["bbox"][2] for s in spans),
            p.rect.height - max(s["bbox"][3] for s in spans),
        ]
        assert min(margins) > 0, (name, margins)
        with Image.open(png) as im:
            px = im.size
            dpi = im.info["dpi"][0]
            assert abs(px[0] / dpi * 25.4 - 190) < 0.06
        audit = dict(
            width_mm=round(width, 4),
            height_mm=round(p.rect.height * 25.4 / 72, 3),
            fonts=sorted(fonts),
            sizes_pt=sorted(sizes),
            pixels=px,
            dpi=round(dpi),
            text_margins_pt=[round(x, 1) for x in margins],
        )
        (F / (name + ".json")).write_text(json.dumps(audit, indent=2))
        print(name, audit)
