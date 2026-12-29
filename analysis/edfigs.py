"""Supplementary figures S1-S6."""

from clinfigs import *
from lifelines import KaplanMeierFitter

SG = (
    pd.read_csv(T / "slide_geometry.csv.gz")
    .query("model=='context' and width==100 and q==.5")
    .copy()
)
GM = ["IEI", "sharpness", "barrier", "dimension", "perimeter_area"]
GL = ["IEI", "Sharpness", "CAF continuity", "Box dimension", "Perimeter/area"]


def noleft(a):
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)


def ed1():
    f = canvas(112)
    t = SG[SG.cohort == "TCGA"]
    r = t.loc[(t.ink / t.tissue).idxmax()]
    img = cv2.imread(f"data/raw/slide/{r.slide}.png")[:, :, ::-1]
    xy = np.load(f"data/processed/maps/{r.slide}.npz")["xy"] / r.mpp
    ih, iw = img.shape[:2]
    h = 44
    w = min(h * iw / ih, 58)
    h = w * ih / iw
    letter(f, 1.5, 3.5, "a", "Suspected ink and retained sampling sites")
    for k in range(2):
        a = ax(f, 4 + k * (w + 4), 8, w, h, True)
        a.imshow(img, alpha=1 if k == 0 else 0.25)
        if k:
            a.scatter(*xy.T, s=0.5, color=MEAS, lw=0, rasterized=True)
        a.set(xlim=(0, iw), ylim=(ih, 0))
    bx = max(2 * (w + 4) + 6, 88)
    letter(f, bx, 3.5, "b", "Xenium registration")
    q = SEC[(SEC.platform == "Xenium") & SEC.dice.notna()]
    ok = q.registered.astype(str) == "True"
    a = ax(f, bx + 11, 11, 167 - bx, 40)
    a.axvline(0.8, color=NEUT, lw=0.6)
    a.axhline(0.1, color=NEUT, lw=0.6)
    a.scatter(q.dice[ok], q.detail[ok], s=13, fc=MEAS, ec="white", lw=0.4)
    a.scatter(q.dice[~ok], q.detail[~ok], s=13, fc="white", ec=PRED, lw=0.9)
    a.set(
        xlabel="Contour Dice",
        ylabel="Local detail correlation",
        xticks=[0.80, 0.85, 0.90, 0.95, 1.0],
        xlim=(0.78, 1.005),
        ylim=(-0.02, 0.8),
    )
    key(f, bx + 13, 9.3, [("Accepted", MEAS, "o", 1), ("Rejected", PRED, "o", 0)], 16)
    SG["flag"] = 100 * (1 - SG.kept / SG.tissue)
    rng = np.random.default_rng(512)
    for i, (k, lab, t) in enumerate(
        [
            ("mpp", "Pixel spacing (µm)", "Effective resolution"),
            ("flag", "Flagged tissue (%)", "Excluded tissue"),
        ]
    ):
        letter(f, 1.5 + 57 * i, 63, "cd"[i], t)
        a = ax(f, 14 + 57 * i, 70, 38, 33)
        for j, c in enumerate(["TCGA", "CPTAC"]):
            v = SG.loc[SG.cohort == c, k]
            a.scatter(
                j + rng.uniform(-0.2, 0.2, len(v)),
                v,
                s=2.6,
                color=[MEAS, EPI][j],
                alpha=0.45,
                lw=0,
                rasterized=True,
            )
            a.plot([j - 0.28, j + 0.28], [v.median()] * 2, color=INK, lw=1.1)
        a.set(
            xlim=(-0.5, 1.5), xticks=[0, 1], xticklabels=["TCGA", "CPTAC"], ylabel=lab
        )
    letter(f, 116, 63, "e", "Donor and study hold-out")
    d = pd.read_csv(T / "expression_summary.csv").query(
        "model=='context' and platform=='V'"
    )
    a = ax(f, 137, 70, 41, 33)
    for i, k in enumerate(["HVG", "Epithelium", "myCAF", "CD8_effector"]):
        for s, c, m, fl, dy in [
            ("donor", MEAS, "o", 1, -0.14),
            ("cohort", MEAS, "s", 0, 0.14),
        ]:
            v = d[(d.test == s) & (d.metric == k)].iloc[0]
            forest(a, v.median_r, v.lo, v.hi, i + dy, c, m, fl)
    a.axvline(0, color=AX, lw=0.5)
    a.set(
        yticks=range(4),
        yticklabels=["Variable genes", "Epithelium", "myCAF", "CD8 effector"],
        ylim=(3.6, -0.6),
        xlabel="Within-section Pearson r",
    )
    noleft(a)
    key(f, 139, 67.5, [("Donor", MEAS, "o", 1), ("Study", MEAS, "s", 0)], 14)
    save(f, "ED_Fig1")


def ed2():
    f = canvas(62.5)
    letter(f, 1.5, 3.5, "a", "Gene-level accuracy")
    d = (
        pd.read_csv(T / "expression_summary.csv")
        .query("model=='context' and platform=='V' and test=='donor'")
        .set_index("metric")
    )
    by = pd.read_csv(T / "expression_by_donor.csv").query(
        "model=='context' and platform=='V' and test=='donor'"
    )
    a = ax(f, 26, 11, 36, 44)
    K = [
        ("HVG", "Variable genes"),
        ("Immune", "Immune genes"),
        ("Stromal", "Stromal genes"),
        ("Proliferation", "Cell-cycle genes"),
        ("Housekeeping", "Housekeeping"),
        ("Immune_stromal", "Nine programmes"),
    ]
    for i, (k, _) in enumerate(K):
        v = d.loc[k]
        g = by[by.metric == k].pearson
        a.scatter(
            g, i + np.linspace(-0.2, 0.2, len(g)), s=4, color=PRED, alpha=0.35, lw=0
        )
        forest(a, v.median_r, v.lo, v.hi, i, PRED)
    a.axvline(0, color=AX, lw=0.5)
    a.set(
        yticks=range(6),
        yticklabels=[b for _, b in K],
        ylim=(5.6, -0.6),
        xlabel="Within-section Pearson r",
    )
    noleft(a)
    letter(f, 68, 3.5, "b", "Donor spread of each contrast")
    R = pd.read_csv(N / "programme_reliability.csv")
    a = ax(f, 78, 11, 40, 44)
    L = (0, 0.52)
    a.plot(L, L, color=NEUT, lw=0.7)
    a.scatter(R.sd_truth, R.sd_pred, s=13, fc=SUB, ec="white", lw=0.4)
    q = R[R.program == "CD8_effector"].iloc[0]
    a.scatter([q.sd_truth], [q.sd_pred], s=16, fc=PRED, ec="white", lw=0.4)
    a.annotate(
        "CD8", (q.sd_truth, q.sd_pred), (q.sd_truth, q.sd_pred - 0.045), ha="center"
    )
    a.set(
        xlim=L,
        ylim=L,
        xlabel="s.d. across donors, measured",
        ylabel="s.d. across donors, predicted",
        xticks=[0, 0.2, 0.4],
        yticks=[0, 0.2, 0.4],
    )
    letter(f, 126, 3.5, "c", "Shrunken maps")
    F = pd.read_csv(N / "fidelity_requirement.csv")
    F = F[F["mode"] == "shrunken"].pivot(
        index="r_ep", columns="r_cd", values="icc_mean"
    )
    from scipy.interpolate import RectBivariateSpline

    g = np.linspace(0, 1, 201)
    Z = RectBivariateSpline(F.index, F.columns, F.values, kx=1, ky=1)(g, g)
    a = ax(f, 136, 11, 36, 44)
    a.imshow(
        Z.clip(0, 1),
        origin="lower",
        extent=(0, 1, 0, 1),
        cmap=BLUES,
        vmin=0,
        vmax=1,
        aspect="auto",
    )
    cs = a.contour(
        g,
        g,
        Z,
        levels=[0.25, 0.5, 0.75],
        colors=[SUB, "white", "white"],
        linewidths=0.8,
    )
    a.clabel(cs, fmt="%.2f", fontsize=5.5)
    a.plot(q.r, 0.344, "o", ms=5, mfc=PRED, mec="white", clip_on=False, zorder=6)
    a.set(
        xlabel="CD8 map fidelity (r)",
        ylabel="Epithelial map fidelity (r)",
        xticks=[0, 0.5, 1],
        yticks=[0, 0.5, 1],
    )
    cbar(f, 174, 20, 1.6, 26, BLUES, [0, 1], ["0", "1"], None, True)
    txt(f, 173.4, 17, "ICC", fontsize=5.5, color=SUB)
    save(f, "ED_Fig2")


def ed3():
    f = canvas(62.5)
    G = pd.read_csv(T / "geometry_agreement.csv").query(
        "platform=='Visium' and model=='context'"
    )
    letter(f, 1.5, 3.5, "a", "Five geometric measures")
    v = G.query("q==.5 and width==100").set_index("metric")
    a = ax(f, 22, 11, 34, 44)
    for i, k in enumerate(GM):
        b = v.loc[k]
        forest(a, b.icc, b.lower, b.upper, i, PRED)
    a.axvline(0, color=AX, lw=0.5)
    a.set(
        yticks=range(5),
        yticklabels=GL,
        ylim=(4.6, -0.6),
        xlim=(-1, 1),
        xticks=[-1, -0.5, 0, 0.5, 1],
        xlabel="Donor-level ICC",
    )
    a.tick_params(axis="x", labelsize=5.5)
    noleft(a)
    letter(f, 61, 3.5, "b", "Difference against mean")
    A = pd.read_csv(N / "programme_contrast_sections.csv")
    q = A[A.program == "CD8_effector"].groupby("donor")[["truth", "pred"]].mean()
    b = v.loc["IEI"]
    a = ax(f, 72, 11, 31, 44)
    a.axhspan(b.loa_low, b.loa_high, color="#F1F3F5", lw=0)
    a.axhline(b.bias, color=INK, lw=0.8)
    a.axhline(0, color=NEUT, lw=0.6)
    a.scatter(
        q.mean(axis=1), q.pred - q.truth, s=14, fc=PRED, ec="white", lw=0.4, zorder=3
    )
    a.set(xlabel="Mean of both", ylabel="Predicted − measured IEI", ylim=(-1.35, 1.0))
    letter(f, 108, 3.5, "c", "Boundary settings")
    m = G[(G.metric == "IEI") & G.width.isin([100, 200])].pivot(
        index="q", columns="width", values="icc"
    )
    a = ax(f, 118, 11, 20, 44)
    a.imshow(m, cmap=DIV, vmin=-1, vmax=1, aspect="auto")
    [
        a.text(
            j,
            i,
            f"−{abs(x):.2f}" if x < 0 else f"{x:.2f}",
            ha="center",
            va="center",
            fontsize=6,
        )
        for i, r in enumerate(m.values)
        for j, x in enumerate(r)
    ]
    a.set(
        xticks=[0, 1],
        xticklabels=["≤100", "200"],
        yticks=range(3),
        yticklabels=["40", "50", "60"],
        xlabel="Outer band (µm)",
        ylabel="Epithelial cut (percentile)",
    )
    a.tick_params(length=0)
    [s.set_visible(False) for s in a.spines.values()]
    letter(f, 143, 3.5, "d", "Shuffled dimension")
    E = (
        pd.read_csv(T / "interface_error_sections.csv")
        .groupby("donor")
        .mean(numeric_only=True)
    )
    a = ax(f, 152, 11, 26, 44)
    L = (1.0, 1.85)
    a.plot(L, L, color=NEUT, lw=0.7)
    a.scatter(E.dimension, E.null_dimension, s=13, fc=SUB, ec="white", lw=0.4)
    a.set(
        xlim=L,
        ylim=L,
        xticks=[1, 1.4, 1.8],
        xlabel="Measured",
        ylabel="Shuffled epithelium",
    )
    a.text(
        0.05,
        0.93,
        f"ρ = {spearmanr(E.dimension, E.null_dimension).statistic:.2f}",
        transform=a.transAxes,
    )
    save(f, "ED_Fig4")


def ed4():
    f = canvas(60.5)
    D = pd.read_csv(N / "xenium_cell_exclusion.csv")
    S = pd.read_csv(N / "xenium_cell_sensitivity.csv")
    b = D.groupby("donor").mean(numeric_only=True)
    s = S.groupby("donor").mean(numeric_only=True)
    P = [
        (
            "a",
            "Second cell-typing rule",
            s.grid,
            s.cell_alt,
            "Grid-scale IEI",
            r"Cell-level exclusion (log$_2$ ratio)",
        ),
        (
            "b",
            "Two cell-typing rules",
            s.cell_100,
            s.cell_alt,
            r"Count majority (log$_2$ ratio)",
            r"Scaled score (log$_2$ ratio)",
        ),
        (
            "c",
            "Prediction and cells",
            b.dropna(subset=["pred"]).pred,
            b.dropna(subset=["pred"]).cell_100,
            "Predicted IEI, joint model",
            r"Cell-level exclusion (log$_2$ ratio)",
        ),
    ]
    for i, (l, t, x, y, xl, yl) in enumerate(P):
        letter(f, 1.5 + 45 * i, 3.5, l, t)
        a = ax(f, 11 + 45 * i, 11, 32, 42)
        a.scatter(x, y, s=14, fc=[MEAS, MEAS, PRED][i], ec="white", lw=0.4)
        a.set(xlabel=xl, ylabel=yl, ylim=(0, 5.2))
        a.text(
            0.05,
            0.93,
            f"ρ = {spearmanr(x, y).statistic:.2f}, {len(x)} donors".replace("-", "−"),
            transform=a.transAxes,
        )
    letter(f, 137, 3.5, "d", "Nest classification")
    a = ax(f, 150, 11, 26.5, 42)
    o = D.sort_values("boundary_auc").reset_index(drop=True)
    a.scatter(o.boundary_auc, range(17), s=9, color=MEAS, lw=0)
    a.axvline(0.5, color=NEUT, lw=0.6)
    a.set(
        xlim=(0.45, 1.01),
        xticks=[0.5, 0.75, 1],
        xticklabels=["0.5", "0.75", "1"],
        yticks=[],
        ylabel="17 specimens",
        xlabel="AUC",
    )
    save(f, "ED_Fig3")


def ed5():
    f = canvas(116.5)
    for i, (k, l, x, y) in enumerate(
        [
            ("mean_cd8", "bulk_cd8", "Predicted mean CD8", "Bulk CD8 signature"),
            ("IEI", "bulk_cd8", "Predicted IEI", "Bulk CD8 signature"),
            ("IEI", "T_cell", "Predicted IEI", "Deconvolved T-cell coefficient"),
        ]
    ):
        q = TC[[k, l]].dropna()
        letter(
            f,
            1.5 + 60 * i,
            3.5,
            "abc"[i],
            [
                "Total predicted CD8",
                "Index and bulk CD8",
                "Index and T-cell coefficient",
            ][i],
        )
        a = ax(f, 13 + 60 * i, 10, 43, 38)
        a.scatter(q[k], q[l], s=4, color=PRED, alpha=0.4, lw=0, rasterized=True)
        g = q.groupby(pd.qcut(q[k], 8), observed=True).median()
        a.plot(g[k], g[l], "-o", color=INK, ms=2.4, lw=0.9)
        a.set(xlabel=x, ylabel=y)
        a.xaxis.set_major_locator(mt.MaxNLocator(4))
        a.text(
            0.04,
            1.02,
            f"ρ = −{abs(spearmanr(q[k], q[l]).statistic):.2f}, n = {len(q)}",
            transform=a.transAxes,
        )
    letter(f, 1.5, 62, "d", "Two slides, same patient")
    s = pd.read_csv(N / "slide_programme_contrast.csv")
    s = s[s.source == "slide"].groupby("case").filter(lambda g: len(g) > 1)
    v = np.array([g.CD8_effector.values[:2] for _, g in s.groupby("case")])
    a = ax(f, 13, 69, 34, 40)
    L = (-0.13, 0.16)
    a.plot(L, L, color=NEUT, lw=0.7)
    a.scatter(*v.T, s=12, fc=PRED, ec="white", lw=0.4)
    a.set(
        xlim=L,
        ylim=L,
        xlabel="Predicted IEI, slide 1",
        ylabel="Predicted IEI, slide 2",
        xticks=[-0.1, 0, 0.1],
        yticks=[-0.1, 0, 0.1],
    )
    a.text(0.05, 0.93, f"ICC = {icc(*v.T):.2f}, n = {len(v)}", transform=a.transAxes)
    letter(f, 54, 62, "e", "Correlation between measures")
    a = ax(f, 67, 69, 46, 40)
    z = TC[GM].corr(method="spearman").values
    a.imshow(z, cmap=DIV, vmin=-1, vmax=1, aspect="auto")
    [
        a.text(
            j,
            i,
            "1" if i == j else f"{z[i, j]:.2f}".replace("-", "−"),
            ha="center",
            va="center",
            fontsize=5.5,
            color="white" if abs(z[i, j]) > 0.6 else INK,
        )
        for i in range(5)
        for j in range(5)
    ]
    a.set(xticks=range(5), yticks=range(5), yticklabels=GL)
    a.set_xticklabels(["IEI", "Sharp.", "CAF", "Dim.", "P/A"])
    a.tick_params(length=0)
    [q.set_visible(False) for q in a.spines.values()]
    letter(f, 116, 62, "f", "Subgroups")
    C = pd.read_csv(T / "cox.csv").query("term=='IEI' and cohort=='TCGA'")
    a = ax(f, 137, 69, 41, 40)
    for i, m in enumerate(["HPV Positive", "HPV Negative", "Joint geometry"]):
        for ep, mk, fl, dy in [("OS", "o", 1, -0.13), ("PFI", "s", 0, 0.13)]:
            q = C[(C.model == m) & (C.endpoint == ep)].iloc[0]
            hr(a, q.HR, q.lo, q.hi, i + dy, MEAS, mk, fl)
    a.set(
        yticks=range(3),
        yticklabels=["HPV positive", "HPV negative", "All five\nmeasures"],
        ylim=(2.6, -0.6),
        xlabel="Hazard ratio per s.d. of IEI",
    )
    logx(a, (0.5, 2.4), [0.5, 1, 2])
    key(f, 139, 67, [("OS", MEAS, "o", 1), ("PFI", MEAS, "s", 0)], 12)
    save(f, "ED_Fig5")


def ed6():
    f = canvas(136.5)
    K = pd.read_csv(T / "km_summary.csv")
    G3 = [("Low", "#9CC3DE"), ("Middle", "#4583B2"), ("High", "#0C2D52")]
    for k, (ep, t) in enumerate(
        [("OS", "Overall survival"), ("PFI", "Progression-free interval")]
    ):
        x = 15 + 60 * k
        letter(f, 1.5 + 60 * k, 3.5, "ab"[k], t)
        a = ax(f, x, 10, 40, 36)
        d = TC[(TC[ep + "_days"] > 0) & TC[ep].notna()]
        rows = []
        for g, c in G3:
            q = d[d.tertile == g]
            y = q[ep + "_days"] / 365.25
            s = KaplanMeierFitter().fit(y, q[ep]).survival_function_.iloc[:, 0]
            a.step(s.index, s, where="post", color=c, lw=1.1)
            rows.append([(y >= j).sum() for j in range(6)])
        a.set(
            xlim=(0, 5),
            ylim=(0, 1.02),
            xticks=range(6),
            yticks=[0, 0.25, 0.5, 0.75, 1],
            ylabel="Survival" if k == 0 else "Event-free",
            xlabel="Years",
        )
        a.text(
            0.05,
            0.06,
            f"Log-rank P = {K[K.endpoint == ep].logrank_p.iloc[0]:.2f}",
            transform=a.transAxes,
        )
        for i, ((g, _), r) in enumerate(zip(G3, rows)):
            txt(f, x - 3, 58 + i * 3.2, g, ha="right", fontsize=5.5)
            [
                txt(f, x + j * 8, 58 + i * 3.2, str(n), ha="center", fontsize=5.5)
                for j, n in enumerate(r)
            ]
    key(f, 27, 70, [(g + " IEI", c, "-", 1) for g, c in G3], [20, 23])
    letter(f, 122, 3.5, "c", "Decision curves, 3-year OS")
    z = pd.read_csv(T / "decision_curve.csv").query("endpoint=='OS'")
    a = ax(f, 135, 10, 43, 36)
    M = [
        ("Clinical", NEUT, "-"),
        ("Clinical + bulk", MEAS, "-"),
        ("Clinical + bulk + geometry", PRED, "-"),
    ]
    for m, c, ls in M:
        w = z[z.model == m]
        a.plot(w.threshold, w.net_benefit, color=c, lw=1.2)
    a.plot(w.threshold, w.treat_all, color=AX, lw=0.7, ls=(0, (3, 2)))
    a.axhline(0, color=AX, lw=0.5)
    a.set(
        ylim=(-0.09, 0.42),
        xlabel="Risk threshold",
        ylabel="Net benefit",
        xticks=[0.1, 0.3, 0.5, 0.7],
    )
    [
        key(
            f,
            137,
            58 + 3.6 * i,
            [
                (
                    ["Clinical", "Clinical, bulk RNA", "Clinical, bulk RNA, geometry"][
                        i
                    ],
                    M[i][1],
                    "-",
                    1,
                )
            ],
        )
        for i in range(3)
    ]
    rule(f, 137, 68.8, 140.4, 68.8, color=AX, lw=0.8, ls=(0, (2, 1.5)))
    txt(f, 141.4, 68.8, "Treat all")
    V = pd.read_csv(T / "survival_performance.csv")
    letter(f, 1.5, 79, "d", "Discrimination by year, OS")
    a = ax(f, 15, 87, 46, 42)
    s = V[V.endpoint == "OS"].set_index("model")
    [
        a.plot(
            range(1, 6),
            [s.loc[m, f"AUC{365 * j}"] for j in range(1, 6)],
            "-o",
            color=c,
            ms=3,
            lw=1.1,
        )
        for m, c, _ in M
    ]
    a.set(
        xticks=range(1, 6), xlabel="Years", ylabel="Time-dependent AUC", ylim=(0.5, 0.7)
    )
    letter(f, 68, 79, "e", "Held-out concordance")
    O = [
        ("Clinical", "Clinical"),
        ("Bulk only", "Bulk RNA"),
        ("Morphology MIL", "Image model"),
        ("Slide means", "Slide means"),
        ("Geometry", "Five measures"),
        ("Clinical + bulk", "Clinical, bulk RNA"),
        ("Clinical + bulk + IEI", "Clinical, bulk RNA, IEI"),
        ("Clinical + bulk + geometry", "Clinical, bulk RNA, five measures"),
    ]
    a = ax(f, 108, 87, 70, 42)
    for i, (m, _) in enumerate(O):
        for ep, mk, fl, dy in [("OS", "o", 1, -0.15), ("PFI", "s", 0, 0.15)]:
            q = V[(V.endpoint == ep) & (V.model == m)].iloc[0]
            forest(a, q.C, q.lo, q.hi, i + dy, MEAS, mk, fl)
    a.axvline(0.5, color=AX, lw=0.5)
    a.set(
        yticks=range(8),
        yticklabels=[b for _, b in O],
        ylim=(7.6, -0.6),
        xlabel="Harrell's C",
    )
    noleft(a)
    key(f, 150, 79, [("OS", MEAS, "o", 1), ("PFI", MEAS, "s", 0)], 12)
    save(f, "ED_Fig6")


if __name__ == "__main__":
    for k in sys.argv[1:] or "123456":
        globals()["ed" + k]()
