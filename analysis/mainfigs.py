"""Main figures 1-4."""

from nmstyle import *
import cv2
from scipy.stats import rankdata, spearmanr
from geometry import geometry, lattice, icc, EP, CD, CAF, PROGS

LAB = dict(
    Epithelium="Epithelium",
    CD8_effector="CD8 effector",
    Exhaustion="Exhaustion",
    myCAF="myCAF",
    iCAF="iCAF",
    EMT="Mesenchymal",
    Hypoxia="Hypoxia",
    IFN="Interferon",
    Proliferation="Proliferation",
    Housekeeping="Housekeeping",
    T_cell="T cell",
    Macrophage="Macrophage",
    Endothelium="Endothelium",
)
SEC = pd.read_csv("data/metadata/sections.csv").set_index("section")


def section():
    s, fold, rr = representative()
    z = np.load(f"data/processed/oof/context/{fold}/{s}.npz")
    xy = z["xy"].astype(float)
    _, m = geometry(xy, z["truth"], True, (0.5,), (100,), return_map=True)
    i, d = m[0.5]
    return s, z, xy, np.where(i, 2, np.where((d > 0) & (d <= 103), 1, 0)), rr


rk = lambda v: rankdata(v) / len(v)


def fig1():
    f = canvas(122)
    s, z, xy, comp, _ = section()
    mpp = SEC.loc[s].mpp
    img = cv2.imread(f"data/processed/spatial/{s}.png")[:, :, ::-1]
    letter(f, 1.5, 3.5, "a", "One contrast, two measured inputs")
    lo, hi = xy.min(0) - 100, xy.max(0) + 100
    h = 40
    w = h * (hi - lo)[0] / (hi - lo)[1]
    X = [4 + k * (w + 5.5) for k in range(4)]
    a = ax(f, X[0], 11, w, h, True)
    a.imshow(
        img,
        extent=(0, img.shape[1] * mpp, img.shape[0] * mpp, 0),
        interpolation="lanczos",
    )
    a.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]))
    a.plot([lo[0], lo[0] + 1000], [hi[1] + 90] * 2, color=INK, lw=1.2, clip_on=False)
    for x, v, cm, lim in [
        (X[1], rk(z["truth"][:, EP]), BLUES, (0, 1)),
        (X[2], comp, COMP, (0, 2)),
        (X[3], rk(z["truth"][:, CD]), BLUES, (0, 1)),
    ]:
        hexes(ax(f, x, 11, w, h), xy, v, cm, lim)
    for x, t in zip(
        X, ["H&E", "Epithelial programme", "Compartments", "CD8 programme"]
    ):
        txt(f, x + w / 2, 8.6, t, ha="center")
    cbar(f, X[1] + 4, 54, w - 8, 1.6, BLUES, [0, 1], ["Low", "High"])
    cbar(f, X[3] + 4, 54, w - 8, 1.6, BLUES, [0, 1], ["Low", "High"])
    u = X[3] + w + 7
    box(f, u, 13, 178 - u, 37, "#F5F7F9")
    txt(f, u + 4, 18, "Immune exclusion index (IEI)", fontsize=6.5, weight="bold")
    txt(f, u + 4, 26.5, r"log$_2$", fontsize=7)
    m0 = u + 12.5
    rule(f, m0, 26.5, m0 + 33, 26.5, color=INK, lw=0.6)
    f.add_artist(
        Rectangle(
            ((m0 + 1) / W, 1 - 25 / f.mm),
            2.8 / W,
            2.2 / f.mm,
            fc=BAND,
            transform=f.transFigure,
        )
    )
    txt(f, m0 + 5, 23.9, "CD8 in outer 100 µm")
    f.add_artist(
        Rectangle(
            ((m0 + 1) / W, 1 - 30.2 / f.mm),
            2.8 / W,
            2.2 / f.mm,
            fc=EPI,
            transform=f.transFigure,
        )
    )
    txt(f, m0 + 5, 29.1, "CD8 in epithelium")
    txt(f, u + 4, 38, "Above 0   higher outside epithelium", color=INK)
    txt(f, u + 4, 42.5, "Below 0   higher within epithelium", color=INK)
    rule(f, 2, 60.5, 178, 60.5, color=GRID)
    letter(f, 1.5, 65, "b", "Independent people behind each layer of evidence")
    C = [
        (
            "Visium",
            12,
            "12 donors",
            "20 sections · 37,850 spots",
            "Paired expression",
            MEAS,
        ),
        (
            "Xenium",
            10,
            "10 donors",
            "17 specimens · 1.15 million cells",
            "Cell positions",
            MEAS,
        ),
        (
            "TCGA",
            450,
            "450 patients",
            "472 slides · 8.4 million sites",
            "Bulk RNA, survival",
            PRED,
        ),
        (
            "CPTAC",
            110,
            "110 patients",
            "111 slides · 0.67 million sites",
            "Survival",
            PRED,
        ),
    ]
    for x, wd, (n, k, t1, t2, t3, c) in zip([4, 48, 95, 143], [40, 42, 46, 33], C):
        txt(f, x, 70.5, n, weight="bold", fontsize=6.5)
        txt(f, x + (12 if n != "CPTAC" else 12), 70.5, t1)
        big = k < 20
        a = ax(f, x, 73, {"TCGA": 44, "CPTAC": 30}.get(n, 34), 9.5, True)
        nc = {12: 12, 10: 12, 450: 50, 110: 34}[k]
        p = 1.0 if big else 0.0
        q = np.arange(k)
        a.scatter(q % nc, -(q // nc), s=9 if big else 2.1, c=c, lw=0)
        a.set(
            xlim=(-0.6, nc - 0.4) if big else (-0.6, nc - 0.4),
            ylim=(-8.6 if not big else -1.5, 0.6 if not big else 1.2),
        )
        txt(f, x, 85.5, t2, color=SUB, fontsize=5.7)
        txt(f, x, 89, t3, color=SUB, fontsize=5.7)
    rule(f, 2, 93, 178, 93, color=GRID)
    letter(f, 1.5, 97.5, "c", "Four questions asked in order")
    Q = [
        (
            "1  Map",
            "Does the inferred map",
            "follow the measured map?",
            "Within section",
        ),
        (
            "2  Reference",
            "Is the measured index",
            "reproducible and valid?",
            "Across donors",
        ),
        ("3  Interface", "Do inferred and measured", "indices agree?", "Across donors"),
        (
            "4  Patient",
            "Does the index add",
            "to what is already known?",
            "Across patients",
        ),
    ]
    for k, (a0, b0, c0, d0) in enumerate(Q):
        x = 4 + k * 44.2
        box(f, x, 101.5, 39.5, 18.3, "#F5F7F9")
        rule(f, x, 102, x, 119.3, color=[MEAS, MEAS, PRED, PRED][k], lw=1.6)
        txt(f, x + 3, 105, a0, weight="bold", fontsize=6.5)
        txt(f, x + 3, 109.6, b0)
        txt(f, x + 3, 112.7, c0)
        txt(f, x + 3, 117, d0, color=SUB, fontsize=5.7)
        if k < 3:
            arrow(f, x + 40.2, 110.6, x + 43.6, 110.6)
    save(f, "Fig1")


def fig2():
    f = canvas(118)
    R = (
        pd.read_csv(N / "programme_reliability.csv")
        .sort_values("r", ascending=False)
        .reset_index(drop=True)
    )
    A = (
        pd.read_csv(N / "programme_contrast_sections.csv")
        .groupby(["program", "donor"])
        .r.mean()
    )
    letter(f, 1.5, 3.5, "a", "Predicted versus measured programme maps")
    a = ax(f, 24, 14, 58, 60)
    for i, q in R.iterrows():
        a.barh(i, q.ceiling_r, height=0.62, color="#E9EDF1", zorder=1)
        a.plot([q.ceiling_r] * 2, [i - 0.31, i + 0.31], color=MEAS, lw=1.1, zorder=2)
        d = A[q.program].values
        a.scatter(
            d,
            i + np.linspace(-0.2, 0.2, len(d)),
            s=3.5,
            color=PRED,
            alpha=0.35,
            lw=0,
            zorder=3,
        )
        forest(a, q.r, q.r_lo, q.r_hi, i, PRED)
    a.axvline(0, color=AX, lw=0.5)
    a.set(
        ylim=(12.6, -0.6),
        xlim=(-0.12, 1),
        yticks=range(13),
        yticklabels=[LAB[p] for p in R.program],
        xlabel="Within-section Pearson r",
        xticks=[0, 0.25, 0.5, 0.75, 1],
    )
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    key(f, 24, 10, [("Median (95% CI)", PRED, "o", 1), ("Ceiling", MEAS, "-", 1)], 35)
    letter(f, 90, 3.5, "b", "Held-out section near median performance")
    s, z, xy, comp, rr = section()
    lo, hi = xy.min(0) - 100, xy.max(0) + 100
    h = 31.5
    w = h * (hi - lo)[0] / (hi - lo)[1]
    for j, (nm, c) in enumerate(
        [("Epithelium", EP), ("myCAF", CAF), ("CD8 effector", CD)]
    ):
        x = 99 + j * 24.5
        r = np.corrcoef(z["truth"][:, c], z["pred"][:, c])[0, 1]
        txt(f, x + w / 2, 9.5, nm, ha="center", fontsize=6.5)
        for i, src in enumerate(["truth", "pred"]):
            hexes(
                ax(f, x, 12.5 + i * 35, w, h),
                xy,
                rk(z[src][:, c]),
                bar=1000 if (i == 1 and j == 0) else None,
            )
        txt(f, x + w / 2, 81.5, f"r = {r:.2f}".replace("-", "−"), ha="center")
    for i, t in enumerate(["Measured", "Predicted"]):
        txt(f, 96.5, 12.5 + 35 * i + h / 2, t, rotation=90, ha="center")
    cbar(f, 171.4, 34, 1.8, 24, BLUES, [0, 0.5, 1], ["0", "50", "100"], None, True)
    txt(f, 177.5, 31, "Rank (%)", fontsize=5.5, color=SUB, ha="right")
    letter(f, 1.5, 87, "c", "Alternative models")
    E = pd.read_csv(T / "expression_summary.csv").query(
        "test=='donor' and platform=='V'"
    )
    a = ax(f, 24, 92, 58, 18.5)
    for i, m in enumerate(["context", "patch", "mse", "raw", "joint"]):
        for k, c, mk, dy in [
            ("Epithelium", EPI, "o", -0.17),
            ("CD8_effector", PRED, "s", 0.17),
        ]:
            q = E[(E.model == m) & (E.metric == k)].iloc[0]
            forest(a, q.median_r, q.lo, q.hi, i + dy, c, mk, ms=2.8)
    a.axvline(0, color=AX, lw=0.5)
    a.set(
        ylim=(4.6, -0.6),
        xlim=(-0.12, 1),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        yticks=range(5),
        yticklabels=[
            "Main model",
            "Single patch",
            "MSE loss only",
            "Raw stain",
            "With Xenium",
        ],
        xlabel="Within-section Pearson r",
    )
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    key(f, 58, 87, [("Epithelium", EPI, "o", 1), ("CD8", PRED, "s", 1)], 19)
    letter(f, 90, 87, "d", "Prediction errors form patches")
    M = (
        pd.read_csv(N / "error_structure.csv")
        .groupby(["program", "donor"])
        .mean(numeric_only=True)
        .reset_index()
    )
    a = ax(f, 107, 92, 62, 18.5)
    pos = 0
    for k, c in [("Epithelium", EPI), ("CD8_effector", PRED)]:
        q = M[M.program == k]
        for v, m, fl in [("moran_truth", "o", False), ("moran_error", "o", True)]:
            a.scatter(
                q[v],
                pos + np.linspace(-0.22, 0.22, len(q)),
                s=8,
                fc=c if fl else "white",
                ec=c,
                lw=0.6,
            )
            a.plot([q[v].median()] * 2, [pos - 0.36, pos + 0.36], color=INK, lw=1)
            pos += 1
    a.set(
        yticks=range(4),
        yticklabels=[
            "Epithelium, measured",
            "Epithelium, error",
            "CD8, measured",
            "CD8, error",
        ],
        ylim=(3.6, -0.6),
        xlim=(0, 1),
        xlabel="Spatial autocorrelation (Moran's I)",
    )
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    save(f, "Fig2")


def fig3():
    f = canvas(119)
    B = pd.read_csv(N / "count_split_sections.csv.gz")
    B = (
        B[B.program == "CD8_effector"]
        .groupby(["rep", "donor"])[["a", "b"]]
        .mean()
        .reset_index()
    )
    R = pd.read_csv(N / "programme_reliability.csv").set_index("program")
    letter(f, 1.5, 3.5, "a", "Split-transcript reproducibility")
    a = ax(f, 14, 11, 40, 40)
    L = (-0.95, 1.45)
    a.plot(L, L, color=NEUT, lw=0.7, zorder=1)
    a.scatter(B.a, B.b, s=5, color=MEAS, alpha=0.28, lw=0, rasterized=True)
    m = B.groupby("donor")[["a", "b"]].mean()
    a.scatter(m.a, m.b, s=13, fc=MEAS, ec="white", lw=0.5, zorder=4)
    a.set(
        xlim=L,
        ylim=L,
        xlabel="Measured IEI, half A",
        ylabel="Measured IEI, half B",
        xticks=[-0.5, 0, 0.5, 1],
        yticks=[-0.5, 0, 0.5, 1],
    )
    a.text(
        0.05,
        0.93,
        f"ICC = {R.loc['CD8_effector'].split_icc:.2f}",
        transform=a.transAxes,
        fontsize=6.5,
    )
    letter(f, 62, 3.5, "b", "Sections from the same donor")
    A = pd.read_csv(N / "programme_contrast_sections.csv")
    A = A[A.program == "CD8_effector"]
    o = A.groupby("donor").truth.mean().sort_values().index
    a = ax(f, 74, 11, 47, 40)
    for i, d in enumerate(o):
        q = A[A.donor == d]
        if len(q) > 1:
            a.plot([i, i], [q.truth.min(), q.truth.max()], color=MEAS, lw=0.8)
        a.scatter([i] * len(q), q.truth, s=11, fc=MEAS, ec="white", lw=0.4, zorder=3)
        a.scatter(
            [i],
            [q.pred.mean()],
            s=10,
            marker="D",
            fc=PRED,
            ec="white",
            lw=0.4,
            zorder=4,
        )
    a.axhline(0, color=NEUT, lw=0.6, zorder=0)
    a.set(
        xticks=range(12),
        xticklabels=[],
        xlabel="Twelve donors, ordered by measured mean",
        ylabel="IEI",
        xlim=(-0.6, 11.6),
        ylim=(-1.05, 1.45),
        yticks=[-1, -0.5, 0, 0.5, 1],
    )
    key(f, 76, 9.3, [("Measured", MEAS, "o", 1), ("Predicted mean", PRED, "D", 1)], 22)
    letter(f, 129, 3.5, "c", "Agreement with cell positions")
    D = pd.read_csv(N / "xenium_cell_exclusion.csv")
    b = D.groupby("donor")[["grid", "cell_100"]].mean()
    a = ax(f, 140, 11, 38, 40)
    a.scatter(D.grid, D.cell_100, s=8, fc="white", ec=MEAS, lw=0.6)
    a.scatter(b.grid, b.cell_100, s=15, fc=MEAS, ec="white", lw=0.5, zorder=4)
    a.set(
        xlabel="Grid-scale IEI",
        ylabel=r"Cell-level exclusion (log$_2$ ratio)",
        xlim=(-0.1, 1.25),
        ylim=(-0.2, 4.9),
    )
    a.text(
        0.05,
        0.93,
        f"ρ = {spearmanr(b.grid, b.cell_100).statistic:.2f}, 10 donors",
        transform=a.transAxes,
        fontsize=6.5,
    )
    key(f, 142, 9.3, [("Donor", MEAS, "o", 1), ("Specimen", MEAS, "o", 0)], 14)
    letter(f, 1.5, 63, "d", "One Xenium specimen, from cells to grid")
    e = np.load(N / "xenium_example_cells.npz")
    xy = e["xy"].astype(float)
    s = str(e["section"])
    g = np.load(f"data/processed/spatial/{s}_loc.npz")["xy"].astype(float)
    P = np.load(f"data/processed/targets/{s}.npz")["programs"]
    _, mm = geometry(g, P, False, (0.5,), (100,), return_map=True)
    i, dd = mm[0.5]
    comp = np.where(i, 2, np.where((dd > 0) & (dd <= 103), 1, 0))
    lo, hi = xy.min(0), xy.max(0)
    r0 = (hi - lo)[0] / (hi - lo)[1]
    rot = r0 < 1
    if rot:
        xy = xy[:, ::-1]
        g = g[:, ::-1]
        lo, hi = lo[::-1], hi[::-1]
        r0 = 1 / r0
    w = 54
    h = min(w / r0, 40)
    w = h * r0
    band = (~e["nest"]) & (e["dist"] <= 100)
    col = np.where(e["nest"], 2, np.where(band, 1, 0))
    X = [3, 3 + w + 5, 3 + 2 * w + 10]
    for k, x in enumerate(X):
        a = ax(f, x, 70, w, h, True)
        if k == 0:
            a.scatter(
                *xy.T, c=np.array([REST, BAND, EPI])[col], s=0.35, lw=0, rasterized=True
            )
            q = e["cd8"]
            a.scatter(*xy[q].T, s=1.5, color="#7A1F0B", lw=0, rasterized=True)
            a.plot(
                [lo[0], lo[0] + 1000],
                [hi[1] + 120] * 2,
                color=INK,
                lw=1.2,
                clip_on=False,
            )
        elif k == 1:
            hexes(a, g, comp, COMP, (0, 2), sq=True)
        else:
            hexes(a, g, rk(P[:, CD]), BLUES, (0, 1), sq=True)
        a.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]))
        txt(
            f,
            x + w / 2,
            67.8,
            ["Cells", "Grid compartments, 100 µm", "Grid CD8 programme (rank)"][k],
            ha="center",
        )
    key(
        f,
        13,
        115.5,
        [
            ("Epithelial nest", EPI, "s!", 1),
            ("Outer 100 µm", BAND, "s!", 1),
            ("Other tissue", REST, "s!", 1),
            ("CD8 T cell", "#7A1F0B", "o", 1),
        ],
        [25, 27, 23],
    )
    cbar(f, X[2] + w / 2 - 10, 114.4, 20, 1.6, BLUES, [], [])
    txt(f, X[2] + w / 2 - 11.5, 115.3, "Low", ha="right", fontsize=5.5, color=SUB)
    txt(f, X[2] + w / 2 + 11.5, 115.3, "High", fontsize=5.5, color=SUB)
    save(f, "Fig3")


def fig4():
    f = canvas(124)
    R = pd.read_csv(N / "programme_reliability.csv").set_index("program")
    A = pd.read_csv(N / "programme_contrast_sections.csv")
    q = A[A.program == "CD8_effector"].groupby("donor")[["truth", "pred"]].mean()
    ci = (
        pd.read_csv(T / "geometry_agreement.csv")
        .query(
            "platform=='Visium' and model=='context' and metric=='IEI' and q==.5 and width==100"
        )
        .iloc[0]
    )
    R.loc["CD8_effector", ["icc_lo", "icc_hi"]] = [ci.lower, ci.upper]
    letter(f, 1.5, 3.5, "a", "Immune exclusion index")
    a = ax(f, 14, 11, 44, 44)
    L = (-0.6, 1.25)
    a.plot(L, L, color=NEUT, lw=0.7)
    a.scatter(q.truth, q.pred, s=17, fc=PRED, ec="white", lw=0.5, zorder=3)
    a.set(
        xlim=L,
        ylim=L,
        xlabel="Measured IEI",
        ylabel="Predicted IEI",
        xticks=[-0.5, 0, 0.5, 1],
        yticks=[-0.5, 0, 0.5, 1],
    )
    c = R.loc["CD8_effector"]
    a.text(0.05, 0.93, f"ICC = −{abs(c.icc):.2f}", transform=a.transAxes, fontsize=6.5)
    a.text(
        0.05,
        0.855,
        f"s.d. {c.sd_truth:.2f} measured, {c.sd_pred:.2f} predicted",
        transform=a.transAxes,
        fontsize=5.7,
        color=SUB,
    )
    a.text(
        0.42,
        0.46,
        "Identity",
        rotation=45,
        ha="right",
        va="bottom",
        fontsize=5.5,
        color=SUB,
    )
    letter(f, 67, 3.5, "b", "Contrasts across 13 programmes")
    a = ax(f, 90, 11, 88, 44)
    O = R.sort_values("r", ascending=False)
    for i, (p, v) in enumerate(O.iterrows()):
        a.plot([v.icc_hi, v.split_icc], [i, i], color=GRID, lw=0.8, zorder=1)
        forest(a, v.icc, v.icc_lo, v.icc_hi, i, PRED, ms=3.2)
        a.plot(v.split_icc, i, "o", ms=3.4, color=MEAS, mec="white", mew=0.4, zorder=5)
    a.axvline(0, color=AX, lw=0.5)
    a.set(
        xlim=(-0.6, 1.03),
        ylim=(12.6, -0.6),
        yticks=range(13),
        yticklabels=[LAB[p] for p in O.index],
        xlabel="Donor-level ICC of the outer-to-epithelial contrast",
        xticks=[-0.5, 0, 0.5, 1],
    )
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    key(
        f,
        128,
        3.5,
        [("Predicted", PRED, "o", 1), ("Repeat measurement", MEAS, "o", 1)],
        17,
    )
    letter(f, 1.5, 68, "c", "Supplying one measured input")
    S = pd.read_csv(T / "interface_error_summary.csv").iloc[:3].copy()
    S.loc[0, ["lo", "hi"]] = [ci.lower, ci.upper]
    a = ax(f, 26, 76, 32, 38)
    for i, v in S.iterrows():
        forest(a, v.icc, v.lo, v.hi, i, PRED, fill=i == 0, ms=3.8)
    a.axvline(0, color=AX, lw=0.5)
    a.set(
        ylim=(2.6, -0.6),
        xlim=(-0.6, 1),
        xticks=[-0.5, 0, 0.5, 1],
        yticks=range(3),
        yticklabels=["Both predicted", "Measured\nboundary", "Measured\nCD8"],
        xlabel="IEI agreement (ICC)",
    )
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    letter(f, 67, 68, "d", "Simulated map fidelity")
    F = pd.read_csv(N / "fidelity_requirement.csv")
    F = F[F["mode"] == "matched"].pivot(index="r_ep", columns="r_cd", values="icc_mean")
    from scipy.interpolate import RectBivariateSpline

    g = np.linspace(0, 1, 201)
    Z = RectBivariateSpline(F.index, F.columns, F.values, kx=1, ky=1)(g, g)
    a = ax(f, 90, 76, 38, 38)
    im = a.imshow(
        Z.clip(0, 1),
        origin="lower",
        extent=(0, 1, 0, 1),
        cmap=BLUES,
        vmin=0,
        vmax=1,
        aspect="auto",
        interpolation="bilinear",
    )
    cs = a.contour(
        g,
        g,
        Z,
        levels=[0.25, 0.5, 0.75],
        colors=["#5B6168", "white", "white"],
        linewidths=0.8,
    )
    a.clabel(cs, fmt="%.2f", fontsize=5.5, inline_spacing=2)
    a.plot(
        R.loc["CD8_effector"].r,
        R.loc["Epithelium"].r,
        "o",
        ms=5,
        mfc=PRED,
        mec="white",
        mew=0.8,
        clip_on=False,
        zorder=6,
    )
    a.annotate("This model", (0.02, 0.344), (0.13, 0.345), fontsize=6, va="center")
    a.set(
        xlabel="CD8 map fidelity (r)",
        ylabel="Epithelial map fidelity (r)",
        xticks=[0, 0.25, 0.5, 0.75, 1],
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    cbar(f, 131, 80, 1.8, 28, BLUES, [0, 1], ["0", "1"], None, True)
    txt(f, 131, 77, "ICC", fontsize=5.7, color=SUB)
    a = ax(f, 150, 76, 26.5, 38)
    U = pd.read_csv(N / "requirement_unstructured.csv")
    dg = np.array([F.loc[k, k] for k in F.index])
    a.plot(U.f, U.icc, color=NEUT, lw=1.2)
    a.plot(F.index, dg, color=MEAS, lw=1.4)
    a.axhline(0.75, color=AX, lw=0.5, ls=(0, (3, 2)))
    a.set(
        xlim=(0, 1),
        ylim=(-0.05, 1.02),
        xticks=[0, 0.5, 1],
        yticks=[0, 0.25, 0.5, 0.75, 1],
        xticklabels=["0", "0.5", "1"],
        xlabel="Fidelity of both maps (r)",
        ylabel="ICC",
    )
    a.text(0.30, 0.47, "Scattered\nerror", fontsize=5.7, color=SUB, ha="center")
    a.text(0.76, 0.33, "Patchy\nerror", fontsize=5.7, ha="center")
    letter(f, 142, 68, "e", "Error structure")
    save(f, "Fig4")


if __name__ == "__main__":
    for k in sys.argv[1:] or "1234":
        globals()["fig" + k]()
