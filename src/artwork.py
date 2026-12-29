"""Prepare article-specific vector illustrations and sensitivity analyses."""

import sys, shutil
from matplotlib.patches import (
    FancyBboxPatch,
    Ellipse,
    Circle,
    Polygon,
    Rectangle,
    Arc,
    RegularPolygon,
)
from artstyle import *

study = 4
deep = "#564471"
plum = "#8A78B9"
sea = "#347D7E"
slate = "#64748B"
grey = "#CDD2DF"
mint = "#E4F1EF"
mist = "#EFECF7"
frost = "#F3F5FA"
rose = "#DCB4BF"


def read(name):
    p = Path("results/sensitivity") / (name + ".csv")
    return pd.read_csv(p if p.exists() else Path("results/tables") / p.name)


def workflow(n):
    f = canvas(118)
    a = f.add_axes([0, 0, 1, 1])
    a.set(xlim=(0, 190), ylim=(118, 0))
    a.axis("off")

    def box(x, y, w, h, fc, ec="none", r=1.7, lw=0.7):
        a.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                fc=fc,
                ec=ec,
                lw=lw,
            )
        )

    def label(x, y, msg, col=ink, fs=7, b=False, ha="center"):
        a.text(
            x,
            y,
            msg,
            ha=ha,
            va="center",
            fontsize=fs,
            weight="bold" if b else "normal",
            color=col,
        )

    def line(x, y, X, Y, c=slate, lw=0.85, ls="-"):
        a.plot([x, X], [y, Y], lw=lw, c=c, ls=ls, solid_capstyle="round")

    def dot(x, y, r, c, edge="none"):
        a.add_patch(Circle((x, y), r, fc=c, ec=edge, lw=0.7))

    def ell(x, y, w, h, fc, ec="none", angle=0):
        a.add_patch(Ellipse((x, y), w, h, angle=angle, fc=fc, ec=ec, lw=0.78))

    def arrow(x, y, X, Y):
        a.annotate(
            "",
            xy=(X, Y),
            xytext=(x, y),
            arrowprops=dict(
                arrowstyle="-|>",
                lw=0.94,
                color=slate,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=7,
            ),
        )

    def wave(x, y, w, c, mode=0):
        t = np.linspace(0, 1, 220)
        amp = np.sin(np.pi * t) ** 1.5
        v = (
            amp * np.sin(2 * np.pi * (5 * t + 4 * t * t))
            if mode == 0
            else np.maximum(0, np.sin(t * 9 * np.pi)) ** 2
        )
        a.plot(x + t * w, y + v * 3, c=c, lw=0.86)

    def lens(x, y):
        dot(x, y, 7.6, deep)
        dot(x, y, 6.9, "white")
        dot(x, y, 6.3, "#B597AE")
        ell(x - 2.1, y + 0.2, 4.8, 10.7, "#F2E4E9", angle=14)
        ell(x + 2.1, y + 0.2, 4.8, 10.7, "#F2E4E9", angle=-14)
        ell(x, y, 2.1, 9.3, deep)
        dot(x - 2.9, y - 2.8, 0.63, "white")

    def icon(x, y, key, c):
        if key == "camera":
            box(x - 9, y - 5, 13, 10, c)
            box(x - 6.5, y - 7, 6, 2.6, c, r=0.7)
            a.add_patch(
                Polygon(
                    [
                        (x + 5, y - 2.8),
                        (x + 9, y - 5),
                        (x + 9, y + 5),
                        (x + 5, y + 2.8),
                    ],
                    fc=c,
                )
            )
            dot(x - 3, y, 3.1, "white")
            dot(x - 3, y, 2.3, c)
            dot(x - 4, y - 1, 0.65, "white")
        elif key == "glottis":
            lens(x, y)
        elif key == "voice":
            box(x - 3.2, y - 7, 6.4, 9.4, c, r=3)
            a.add_patch(
                Arc((x, y - 0.9), 10, 10, theta1=0, theta2=180, color=c, lw=1.1)
            )
            line(x, y + 4, x, y + 7, c, 1.2)
            line(x - 3, y + 7, x + 3, y + 7, c, 1.2)
            for j in [-1, 1]:
                for i in range(3):
                    v = 2.5 - i * 0.63
                    line(
                        x + j * (5.5 + i * 1.9),
                        y - 3 - v,
                        x + j * (5.5 + i * 1.9),
                        y - 3 + v,
                        c,
                        0.77,
                    )
        elif key == "sleep":
            box(x - 10, y - 4, 19.5, 9, "white", c)
            line(x - 10, y - 7, x - 10, y + 7, c, 1.3)
            line(x + 9.5, y + 2, x + 9.5, y + 7, c, 1.3)
            dot(x - 6, y - 0.8, 2.45, c)
            box(x - 3, y - 2.8, 11.3, 5.5, c, r=2.4)
            dot(x + 4, y - 8, 3.05, plum)
            dot(x + 5.3, y - 9, 2.68, "white")
        elif key == "slide":
            box(x - 10, y - 6.8, 20, 13.6, "white", c, r=0.8)
            box(x - 9, y - 5.8, 3.9, 11.6, grey, r=0.35)
            for i in range(8):
                t = i * 0.89
                ell(
                    x + 2 + 3 * np.cos(t),
                    y + 2 * np.sin(t),
                    6.4,
                    4.1,
                    rose,
                    angle=28 * i,
                )
            for i in range(13):
                dot(x + 2 + 4 * np.cos(i * 1.4), y + 3 * np.sin(i * 2.2), 0.47, deep)
        elif key == "cells":
            for i in range(-2, 3):
                for j in range(-2, 3):
                    if abs(i) + abs(j) < 4:
                        dot(
                            x + i * 3.45 + 1.65 * (j % 2) - 0.65,
                            y + j * 3.05,
                            1.54,
                            [c, plum, grey, rose][(i + 2 * j + 4) % 4],
                        )
        elif key == "people":
            for j in [-1, 1, 0]:
                xx = x + 6 * j
                yy = y + 2.8 * (j == 0)
                cc = c if not j else plum
                dot(xx, yy - 4.5, 2.35, cc)
                box(xx - 3.4, yy - 1.7, 6.8, 6.8, cc, "white", 2)
        elif key == "trace":
            wave(x - 10, y - 2, 20, c)
            wave(x - 10, y + 1, 20, plum, 1)
        elif key == "fold":
            for j in range(5):
                for i in range(5):
                    box(
                        x - 9 + i * 3.75,
                        y - 6.6 + j * 2.8,
                        3.14,
                        2.22,
                        c if i == j else grey,
                        r=0.35,
                    )
        elif key == "network":
            for i in [-1, 0, 1]:
                for j in [-1, 1]:
                    line(x - 8, y + 5 * i, x, y + 3.8 * j, slate, 0.52)
                    line(x, y + 3.8 * j, x + 8, y + 5 * i, slate, 0.52)
            for i in [-1, 0, 1]:
                dot(x - 8, y + i * 5, 1.65, plum)
                dot(x + 8, y + i * 5, 1.65, c)
            for j in [-1, 1]:
                dot(x, y + 3.8 * j, 2, deep)
        elif key == "boundary":
            ts = np.linspace(-7, 7, 100)
            u = np.sin(ts * 0.46) * 2
            a.fill_betweenx(y + ts, x - 9, x + u, color="#C9C0DC")
            a.fill_betweenx(y + ts, x + u, x + u + 3, color="#A3D1CC")
            a.plot(x + u, y + ts, c=deep, lw=0.88)
            for j in range(9):
                dot(
                    x - 6 + j * 1.7, y + (j * 3.5 % 12) - 5, 0.7, deep if j < 4 else sea
                )
        elif key == "agreement":
            line(x - 8, y + 6, x + 8, y + 6, slate)
            line(x - 8, y + 6, x - 8, y - 6, slate)
            line(x - 7, y + 5, x + 7, y - 6, slate, 0.62, "--")
            for j, b in enumerate([2, 3, 0, 1, -2, -1, -4]):
                dot(x - 6 + j * 2, y + b, 0.91, c)
        elif key == "mask":
            for j in range(3):
                box(x - 10 + j * 2.5, y - 7 + j * 1.6, 14, 10.5, "white", c)
                ell(x - 3 + j * 2.5, y - 1.75 + j * 1.6, 3.9 - j * 0.65, 8, plum)
        elif key == "survival":
            line(x - 9, y + 6, x + 9, y + 6, slate)
            line(x - 9, y + 6, x - 9, y - 6, slate)
            for j, z in enumerate([c, plum]):
                a.step(
                    np.arange(6) * 3.25 + x - 8,
                    np.array([0, 1, 1.3, 3, 3.5, 4]) * (1.1 + j) + y - 5,
                    where="post",
                    lw=1.05,
                    c=z,
                )
        elif key == "balance":
            line(x, y - 6, x, y + 6, c, 1.3)
            line(x - 4, y + 6, x + 4, y + 6, c, 1.3)
            line(x - 8, y - 4, x + 8, y - 4, c, 1.25)
            for xx in [x - 7, x + 7]:
                line(xx, y - 4, xx - 3, y + 2, c)
                line(xx, y - 4, xx + 3, y + 2, c)
                a.add_patch(Arc((xx, y + 2), 6, 4, theta1=0, theta2=180, lw=1.4, ec=c))
        elif key == "bars":
            for j, v in enumerate([4, 9, 6, 12]):
                box(x - 8 + j * 4.4, y + 6 - v, 3.3, v, c if j % 2 else plum, r=0.55)
            line(x - 9, y + 6, x + 9, y + 6, slate)

    cfg = {
        4: [
            (
                "Spatial references and clinical cohorts",
                "From tissue morphology to an interface measurement",
                "Where does spatial information persist?",
            ),
            [
                ("slide", "Visium", "20 sections  /  12 donors", "37,850 tissue spots"),
                (
                    "cells",
                    "Registered Xenium",
                    "13 samples  /  9 donors",
                    "13,018 paired grid cells",
                ),
                (
                    "people",
                    "Whole-slide cohorts",
                    "450 TCGA patients",
                    "110 CPTAC patients",
                ),
            ],
            [
                (
                    "fold",
                    "Hold out donors",
                    "Group all sections",
                    "from the same donor",
                ),
                (
                    "network",
                    "Predict expression",
                    "Patch features and",
                    "two-hop neighbourhoods",
                ),
                (
                    "boundary",
                    "Define the interface",
                    "Compare outer band",
                    "with epithelial territory",
                ),
                (
                    "balance",
                    "Exchange inputs",
                    "Fix the boundary or",
                    "the CD8 programme",
                ),
            ],
            [
                ("cells", "Expression", "Held-out spatial correlations"),
                ("agreement", "Exclusion index", "Donor-level agreement"),
                ("survival", "Clinical transfer", "Bulk RNA and survival models"),
            ],
        ]
    }[n]
    for j, (y, k) in enumerate([(4.4, "a"), (39.9, "b"), (83.7, "c")]):
        title(f, 2.2, y, k, cfg[0][j])
    for j, (ico, hd, t1, t2) in enumerate(cfg[1]):
        x = 2.1 + j * 62.65
        c = [deep, plum, sea][j]
        box(x, 9.8, 60.35, 23.6, [mist, frost, mint][j])
        icon(x + 11.4, 21.5, ico, c)
        for y, s, q in [(15, hd, 7.3), (21.4, t1, 6.85), (27, t2, 6.75)]:
            label(x + 23, y, s, c if y == 15 else ink, q, y == 15, "left")
    for j, (ico, hd, t1, t2) in enumerate(cfg[2]):
        x = 22.25 + j * 48.4
        c = [deep, plum, sea, deep][j]
        icon(x, 54.2, ico, c)
        if j < 3:
            if n == 3 and j == 0:
                label(x + 24.1, 54.3, "+", deep, 8.45, True)
            else:
                arrow(x + 14, 54.5, x + 34.4, 54.5)
        label(x, 65.9, hd, c, 7.4, True)
        label(x, 71.1, t1, ink, 6.9)
        label(x, 75.7, t2, ink, 6.9)
    line(2.1, 79.8, 188, 79.8, grey, 0.55)
    for j, (ico, hd, t1) in enumerate(cfg[3]):
        x = 2.1 + j * 62.65
        c = [deep, plum, sea][j]
        box(x, 89, 60.2, 26.7, [mist, frost, mint][j])
        icon(x + 30, 97.4, ico, c)
        label(x + 30, 106.7, hd, c, 7.45, True)
        label(x + 30, 111.5, t1, ink, 6.8)
    save(f, "Fig1_Workflow")


def quad(labels):
    f = canvas(114)
    for i, h in enumerate(labels):
        title(f, 2.1 + (i % 2) * 95, 4.5 + (i // 2) * 57, "abcd"[i], h)
    return f


def yt(a, labs):
    a.set_yticks(range(len(labs)), labs)
    a.set_ylim(len(labs) - 0.5, -0.5)
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)


def spatial():
    f = quad(
        [
            "Contribution of each source to the risk set",
            "Deaths at each tissue source",
            "Overall survival after source deletion",
            "Progression-free interval after source deletion",
        ]
    )
    s = read("source_deletion")
    q = s.query("endpoint=='OS' and omitted!='All'").reset_index(drop=True)
    for j, k in enumerate(["removed", "removed_events"]):
        a = panel(f, 15 + 95 * j, 11, 73.8, 35)
        a.bar(np.arange(26), q[k], color=[deep] + [plum] * 25)
        a.set(
            xticks=[0, 4, 9, 14, 19, 25],
            xticklabels=[1, 5, 10, 15, 20, 26],
            xlabel="Source rank by OS sample size",
            ylabel=["Patients", "Deaths"][j],
            xlim=(-1, 26),
        )
        a.text(
            1.6,
            q[k].iloc[0] * 0.94,
            "CV  /  " + str(int(q[k].iloc[0])),
            color=deep,
            fontsize=6.7,
        )
    for j, ep in enumerate(["OS", "PFI"]):
        a = panel(f, 15 + 95 * j, 68, 73.8, 34)
        t = s[s.endpoint == ep].set_index("omitted")
        g = t.loc[q.omitted]
        a.axhline(1, lw=0.65, c=slate, ls="--")
        a.axhline(t.loc["All", "HR"], lw=0.8, c=sea)
        for ii, (_, z) in enumerate(g.iterrows()):
            c = deep if ii == 0 else plum
            a.plot([ii, ii], [z.lo, z.hi], c=c, lw=0.75)
            a.scatter(ii, z.HR, c=c, s=11)
        a.set(
            xticks=[0, 4, 9, 14, 19, 25],
            xticklabels=[1, 5, 10, 15, 20, 26],
            xlabel="Omitted source rank",
            ylabel="Hazard ratio per s.d.",
            xlim=(-1, 26),
            ylim=(0.64, 1.33),
        )
        a.text(
            0.97,
            0.94,
            "All sources",
            fontsize=6.45,
            ha="right",
            va="top",
            transform=a.transAxes,
            color=sea,
        )
    save(f, "FigS2_Source_deletion")


if __name__ == "__main__":
    for old, new in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), ("S1", "S1")]:
        for suffix in (".pdf", ".png", ".json"):
            (src,) = Path("results/figures").glob("Fig" + str(old) + "_*" + suffix)
            shutil.copyfile(
                src, F / ("Fig" + str(new) + "_" + src.name.split("_", 1)[1])
            )
    workflow(study)
    spatial()
