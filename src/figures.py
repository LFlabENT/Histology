"""190 mm scientific artwork, native quantitative axes and original H&E rasters."""

from style import *
import sys, cv2, json, os
from geometry import geometry, GEOM, EP, CD, CAF, PROGS
from scipy.stats import spearmanr, rankdata
from matplotlib.patches import FancyArrowPatch, Rectangle
from lifelines import KaplanMeierFitter
from matplotlib.colors import TwoSlopeNorm

R = Path("results/tables")
P = Path("data/processed")
O = P / "oof"
S = P / "spatial"


def table(name):
    return pd.read_csv(R / name)


def pathfig(f, x, y, w, h):
    a = panel(f, x, y, w, h, None)
    a.axis("off")
    return a


def line(f, x, y, u, v, **kw):
    p = dict(lw=0.55, color=silver)
    p.update(kw)
    f.add_artist(
        Line2D(
            [x / 190, u / 190],
            [1 - y / f.mm, 1 - v / f.mm],
            transform=f.transFigure,
            **p,
        )
    )


def arrow(f, x, y, u, v):
    f.add_artist(
        FancyArrowPatch(
            (x / 190, 1 - y / f.mm),
            (u / 190, 1 - v / f.mm),
            arrowstyle="-|>",
            mutation_scale=7,
            lw=0.75,
            color=violet,
            transform=f.transFigure,
        )
    )


def label(f, x, y, s, sz=7.1, **kw):
    txt(f, x, y, s, ha="center", fontsize=sz, **kw)


def draw_map(
    a, xy, val, limits=None, colors=cmap, bar=False, dots=4, window=None, **kw
):
    if limits is None:
        limits = np.nanpercentile(val, [3, 97])
    im = a.scatter(
        *xy.T,
        c=val,
        cmap=colors,
        vmin=limits[0],
        vmax=limits[1],
        s=dots,
        marker="h",
        linewidths=0,
        rasterized=True,
        **kw,
    )
    if window is None:
        mn = xy.min(0)
        mx = xy.max(0)
        span = (mx - mn).max() * 1.06
        mid = (mx + mn) / 2
        window = (*mid, span)
    x, y, span = window
    a.set(
        xlim=(x - span / 2, x + span / 2),
        ylim=(y + span / 2, y - span / 2),
        aspect="equal",
    )
    if bar:
        a.plot(
            [x - 0.45 * span, x - 0.45 * span + 1000],
            [y + 0.44 * span] * 2,
            c=graphite,
            lw=1.2,
        )
    return im


def representative():
    t = table("expression_scores.csv.gz")
    t = t[(t.model == "context") & (t.kind == "program") & (t.donor == t.fold)]
    z = t.pivot(index="section", columns="name", values="pearson")[
        ["Epithelium", "CD8_effector"]
    ]
    s = (z - z.median()).abs().sum(1).idxmin()
    fold = t.loc[t.section == s, "fold"].iloc[0]
    return s, np.load(O / "context" / fold / (s + ".npz")), z.loc[s]


def fig1():
    f = canvas(121)
    title(f, 1.8, 3.6, "a", "Spatial reference cohorts")
    title(f, 95, 3.6, "b", "Donor-held-out prediction")
    x = 5
    for j, (cohort, count, sub, details) in enumerate(
        [
            ("Visium", "20 sections", "12 donors", "37,850 tissue spots"),
            ("Xenium", "17 sections", "10 donors", "13 H&E pairs passed QC"),
        ]
    ):
        a = x + 45 * j
        line(f, a, 9, a + 39, 9, color=[dark, violet][j], lw=1.6)
        txt(f, a, 14, cohort, fontsize=8.2, weight="bold", color=dark)
        txt(f, a, 21, count + "  /  " + sub, fontsize=7.1)
        txt(f, a, 27, details, fontsize=6.8)
    label(
        f,
        47,
        35,
        "One donor and all paired sections held out per fold",
        6.9,
        color=graphite,
    )
    s, z, _ = representative()
    m = json.loads((S / (s + ".json")).read_text())
    xy = z["xy"]
    mm = m["mpp"]
    rgb = cv2.imread(str(S / (s + ".png")))[:, :, ::-1]
    center = np.median(xy, axis=0)
    d = xy[np.argmin(((xy - center) ** 2).sum(1))]
    h = round(530 / mm)
    cx, cy = np.rint(d / mm).astype(int)
    a = pathfig(f, 97, 9, 23, 22)
    a.imshow(rgb[cy - h : cy + h, cx - h : cx + h])
    label(f, 108.5, 35, "H&E field", 6.7)
    arrow(f, 120, 20, 127, 20)
    a = pathfig(f, 128, 9, 23, 22)
    a.set(xlim=(-2.3, 2.3), ylim=(-2.3, 2.3), aspect="equal")
    for u in [1, 2]:
        for t in np.arange(6 * u) * np.pi / (3 * u):
            x, y = u * np.cos(t), u * np.sin(t)
            a.plot([0, x], [0, y], lw=0.45, color=silver)
            a.scatter(
                x,
                y,
                s=27 if u == 1 else 15,
                c=violet if u == 1 else pale,
                linewidth=0,
                zorder=2,
            )
    a.scatter([0], [0], s=50, c=dark, zorder=3)
    label(f, 139.5, 35, "Two-hop graph", 6.7)
    arrow(f, 152, 20, 159, 20)
    a = pathfig(f, 160, 9, 27, 22)
    draw_map(a, xy, z["pred"][:, EP], dots=2.1)
    label(f, 173.5, 35, "Program map", 6.7)
    line(f, 2, 40, 188, 40, color=grid)
    title(f, 1.8, 45, "c", "Interface geometry from a measured section")
    title(f, 110, 45, "d", "Frozen-model transfer")
    y = z["truth"]
    mx = xy.max(0)
    mn = xy.min(0)
    mid = (mx + mn) / 2
    span = (mx - mn).max() * 1.08
    _, reg = geometry(xy, y, True, (0.5,), (100,), return_map=True)
    ins, sd = reg[0.5]
    ring = (sd > 0) & (sd <= 103)
    a = pathfig(f, 3, 51, 49, 48)
    a.imshow(rgb, extent=(0, rgb.shape[1] * mm, rgb.shape[0] * mm, 0))
    a.set(
        xlim=(mid[0] - span / 2, mid[0] + span / 2),
        ylim=(mid[1] + span / 2, mid[1] - span / 2),
    )
    a.plot(
        [mid[0] - 0.45 * span, mid[0] - 0.45 * span + 1000],
        [mid[1] + span * 0.45] * 2,
        c=ink,
        lw=1.4,
    )
    label(f, 28, 103, "Visium H&E  ·  1 mm bar", 6.8)
    a = pathfig(f, 55, 51, 49, 48)
    c = mc.ListedColormap(["#D9DAE2", violet, dark])
    draw_map(
        a,
        xy,
        np.where(ins, 2, np.where(ring, 1, 0)),
        [0, 2],
        c,
        dots=(136 * 100 / span) ** 2 * 1.4,
    )
    label(f, 79.5, 103, "Epithelial mask  ·  100 µm band", 6.8)
    for j, (t, c) in enumerate(
        [
            ("Epithelial region", dark),
            ("Outer band", violet),
            ("Other tissue", "#D9DAE2"),
        ]
    ):
        x = 7 + j * 33
        line(f, x, 109.5, x + 4, 109.5, lw=3.1, color=c)
        txt(f, x + 6, 109.5, t, fontsize=6.6)
    label(
        f,
        54,
        116.2,
        "IEI = log2 [(band CD8 + 0.01) / (epithelial CD8 + 0.01)]",
        7.1,
        weight="bold",
        color=dark,
    )
    line(f, 107.5, 49, 107.5, 117, color=grid)
    for j, (a0, b, c, d0) in enumerate(
        [
            (
                "TCGA-HNSC",
                "472 diagnostic slides",
                "450 patients",
                "OS and PFI  ·  bulk RNA",
            ),
            (
                "CPTAC-HNSCC",
                "111 tumour slides",
                "110 patients",
                "External OS assessment",
            ),
        ]
    ):
        yy = 54 + j * 30
        txt(f, 114, yy, a0, fontsize=8, weight="bold", color=dark)
        txt(f, 114, yy + 6.7, b, fontsize=7.2)
        txt(f, 114, yy + 13, c, fontsize=7.2)
        txt(f, 114, yy + 19.3, d0, fontsize=7.2)
        if j == 0:
            line(f, 114, 78, 185, 78, color=grid)
    txt(
        f,
        114,
        113.5,
        "Patient-level aggregation before linkage",
        fontsize=6.5,
        color=graphite,
    )
    save(f, "Fig1_design")


def fig2():
    f = canvas(122)
    title(f, 1.8, 3.6, "a", "Held-out genes and programs")
    title(f, 99, 3.6, "b", "Model sensitivity")
    summ = table("expression_summary.csv")
    q = summ[(summ.test == "donor") & (summ.platform == "V")]
    z = q[q.model == "context"].set_index("metric")
    names = [
        "HVG",
        "Immune",
        "Stromal",
        "Proliferation",
        "Housekeeping",
        "Epithelium",
        "myCAF",
        "CD8_effector",
        "Exhaustion",
        "IFN",
    ]
    labs = [
        "Variable genes",
        "Immune genes",
        "Stromal genes",
        "Cell-cycle genes",
        "Housekeeping",
        "Epithelium",
        "Myofibroblasts",
        "CD8 effector",
        "Exhaustion",
        "Interferon",
    ]
    a = panel(f, 33, 9, 59, 48, "x")
    a.axvline(0, c=graphite, lw=0.6, ls="--")
    a.axhline(4.5, c=silver, lw=0.5)
    by = table("expression_by_donor.csv")
    rng = np.random.default_rng(410)
    for j, k in enumerate(names):
        v = z.loc[k]
        g = by.query(
            "model=='context' and platform=='V' and test=='donor' and metric==@k"
        )
        a.scatter(
            g.pearson, j + rng.uniform(-0.19, 0.19, len(g)), color=pale, s=4.6, lw=0
        )
        forest(a, v.median_r, v.lo, v.hi, j, dark if j >= 5 else graphite)
    a.set(
        yticks=range(len(labs)),
        yticklabels=labs,
        ylim=(9.7, -0.7),
        xlabel="Within-section Pearson r",
        xlim=(-0.37, 0.86),
        xticks=[-0.3, 0, 0.3, 0.6],
    )
    a = panel(f, 129, 11.5, 57, 41, "x")
    models = ["context", "patch", "mse", "raw", "joint"]
    titledata = ["Graph", "Patch only", "MSE only", "Raw stain", "Dual platform"]
    a.axvline(0, c=graphite, ls="--", lw=0.55)
    for j, mode in enumerate(models):
        v = q[q.model == mode].set_index("metric")
        for k, u, c, m in [
            ("HVG", -0.15, graphite, "s"),
            ("Immune_stromal", 0.15, violet, "o"),
        ]:
            r = v.loc[k]
            forest(a, r.median_r, r.lo, r.hi, j + u, c, m)
    a.set(
        yticks=range(5),
        yticklabels=titledata,
        xlim=(-0.013, 0.21),
        ylim=(4.6, -0.6),
        xlabel="Median Pearson r",
        xticks=[0, 0.05, 0.10, 0.15, 0.20],
    )
    key(
        f,
        ["Genes", "Immune and stromal programs"],
        [graphite, violet],
        114,
        65.2,
        19,
        symbols=["s", "o"],
        fills=[True, True],
    )
    title(f, 1.8, 72, "c", "Measured and predicted expression")
    s, z, rr = representative()
    xy = z["xy"]
    label(f, 136, 72, s + "  ·  representative held-out section", 6.6)
    for ii, (pr, col) in enumerate([("Epithelium", EP), ("CD8 effector", CD)]):
        for j, which in enumerate(["truth", "pred"]):
            i = 2 * ii + j
            x = 2 + i * 43
            a = pathfig(f, x, 80, 41, 38)
            v = z[which][:, col]
            t = rankdata(v) / len(v)
            span = np.ptp(xy, 0).max() * 1.06
            draw_map(a, xy, t, [0, 1], dots=(108 * 100 / span) ** 2 * 1.35, bar=j == 0)
            label(
                f,
                x + 20.5,
                77.2,
                pr + "  /  " + ["measured", "predicted"][j],
                6.6,
                weight="bold",
            )
    a = panel(f, 176, 84, 2.8, 27, None)
    a.imshow(
        np.linspace(1, 0, 256)[:, None], cmap=cmap, aspect="auto", extent=(0, 1, 0, 1)
    )
    a.set(xticks=[], yticks=[0, 0.5, 1], yticklabels=["0", "50", "100"])
    a.yaxis.tick_right()
    a.tick_params(length=0)
    label(f, 180, 115.6, "Rank (%)", 6.2)
    save(f, "Fig2_expression")


def fig3():
    f = canvas(119)
    title(f, 1.8, 3.6, "a", "Donor-level agreement")
    title(f, 97.5, 3.6, "b", "Immune exclusion index")
    x = table("geometry_agreement.csv")
    v = x.query(
        "q==0.5 and width==100 and platform=='Visium' and model=='context'"
    ).set_index("metric")
    a = panel(f, 36, 10, 56, 38, "x")
    a.axvline(0, c=graphite, lw=0.6, ls="--")
    for i, k in enumerate(GEOM):
        b = v.loc[k]
        forest(a, b.icc, b.lower, b.upper, i, dark if i == 0 else violet)
    a.set(
        yticks=range(5),
        yticklabels=[
            "Immune exclusion",
            "Sharpness",
            "CAF continuity",
            "Box dimension",
            "Perimeter / area",
        ],
        ylim=(4.6, -0.6),
        xlim=(-1, 1),
        xticks=[-1, -0.5, 0, 0.5, 1],
        xlabel="Absolute-agreement ICC",
    )
    d = table("interface_error_sections.csv").groupby("donor").mean(numeric_only=True)
    x0 = d.truth.values
    y = d.frozen.values
    a = panel(f, 114, 10, 70, 38)
    lims = [min(x0) - 0.08, max(x0) + 0.08]
    a.plot(lims, lims, c=silver, ls="--", lw=0.7)
    a.scatter(x0, y, s=17, c=dark, ec="white", lw=0.5, zorder=4)
    a.set(xlabel="Measured IEI", ylabel="Predicted IEI", xlim=lims, ylim=lims)
    a.text(0.04, 0.9, "12 donors", transform=a.transAxes, fontsize=6.7)
    title(f, 1.8, 64, "c", "Bland–Altman analysis")
    title(f, 68, 64, "d", "Boundary sensitivity")
    title(f, 130, 64, "e", "Source of error")
    a = panel(f, 16.5, 72, 46.5, 35)
    b = v.loc["IEI"]
    a.scatter((x0 + y) / 2, y - x0, c=dark, s=15, ec="white", lw=0.45, zorder=5)
    for k, c, ls in [
        (b.bias, dark, "-"),
        (b.loa_low, violet, "--"),
        (b.loa_high, violet, "--"),
    ]:
        a.axhline(k, c=c, ls=ls, lw=0.8)
    a.set(xlabel="Mean IEI", ylabel="Predicted − measured IEI")
    v0 = x.query("platform=='Visium' and model=='context' and metric=='IEI'").pivot(
        index="q", columns="width", values="icc"
    )
    a = panel(f, 81, 72, 42, 32, None)
    a.imshow(v0, cmap=cmap, vmin=-0.4, vmax=0.4, aspect="auto")
    for i, r in enumerate(v0.values):
        for j, b in enumerate(r):
            a.text(
                j,
                i,
                f"{b:.2f}",
                ha="center",
                va="center",
                fontsize=6.6,
                color="white" if b > 0.12 else ink,
            )
    a.set(
        xticks=[0, 1, 2],
        xticklabels=[50, 100, 200],
        yticks=[0, 1, 2],
        yticklabels=["40", "50", "60"],
        xlabel="Outer band (µm)",
        ylabel="Cut point (percentile)",
    )
    a.tick_params(length=0)
    b = table("interface_error_summary.csv").iloc[:3]
    a = panel(f, 152.5, 72, 33, 35, "x")
    a.axvline(0, ls="--", lw=0.6, c=graphite)
    for i, t in b.iterrows():
        forest(a, t.icc, t.lo, t.hi, i, tones[i])
    a.set(
        yticks=range(3),
        yticklabels=["Both inferred", "Measured\nboundary", "Measured\nCD8"],
        xlim=(-0.6, 0.7),
        xticks=[-0.5, 0, 0.5],
        xlabel="IEI agreement (ICC)",
        ylim=(2.5, -0.5),
    )
    a.tick_params(axis="y", labelsize=6.25)
    save(f, "Fig3_interface")


if __name__ == "__main__":
    for k in sys.argv[1:] or ["1", "2", "3"]:
        globals()["fig" + k]()
