from figures import *
from encode import macenko, grid as qc_grid
from scipy.ndimage import gaussian_filter

cv2.setNumThreads(1)


def matrix_plot(ax, df, labs):
    z = df.corr(method="spearman").values
    pal = mc.LinearSegmentedColormap.from_list(
        "correlation", ["#535C71", "#CDD3DC", "#F8F7FA", "#C5B9DA", "#594B7D"]
    )
    ax.imshow(z, cmap=pal, vmin=-1, vmax=1, aspect="auto")
    for i, r in enumerate(z):
        for j, q in enumerate(r):
            ax.text(
                j,
                i,
                ("1" if i == j else f"{q:.2f}"),
                ha="center",
                va="center",
                fontsize=6.15,
                color="white" if abs(q) > 0.60 else ink,
            )
    ax.set(
        xticks=np.arange(len(z)),
        yticks=np.arange(len(z)),
        xticklabels=labs,
        yticklabels=labs,
    )
    ax.tick_params(length=0, labelsize=6.2)
    plt.setp(ax.get_xticklabels(), rotation=39, ha="right")


def chosen():
    a = table("tcga_linked.csv")
    b = table("slide_geometry.csv.gz")
    b = b.query("model=='context' and cohort=='TCGA' and q==.5 and width==100")
    one = b[b.groupby("case").slide.transform("size") == 1]
    one = one[one.sites.between(*one.sites.quantile([0.25, 0.75]))]
    return [one.loc[(one.IEI - a.IEI.quantile(q)).abs().idxmin()] for q in [0.1, 0.9]]


def plotcase(f, row, y, letter, tag, vmin, vmax):
    lab = f"{tag} IEI   /   {row.case}   /   IEI = {row.IEI:.2f}"
    title(f, 2, y, letter, lab)
    z = np.load(P / "maps" / (row.slide + ".npz"))
    xy = z["xy"]
    yp = z["context"]
    raw = cv2.imread("data/raw/slide/" + row.slide + ".png")[:, :, ::-1]
    mpp = row.mpp
    # Show a 4.8-mm near-central field rich in boundary sites, selected with no outcome information.
    _, regs = geometry(xy, yp, qs=(0.5,), bands=(100,), return_map=True)
    inside, sd = regs[0.5]
    ring = (sd > 0) & (sd <= 103)
    from scipy.spatial import cKDTree

    tree = cKDTree(xy[ring])
    pts = xy[ring][::3]
    amount = tree.query_ball_point(pts, 2100, return_length=True)
    x0, y0 = pts[amount.argmax()]
    side = 4800
    sel = (np.abs(xy[:, 0] - x0) < side * 0.51) & (np.abs(xy[:, 1] - y0) < side * 0.51)
    a = pathfig(f, 3, y + 9, 39, 39)
    a.imshow(raw, extent=(0, raw.shape[1] * mpp, raw.shape[0] * mpp, 0))
    a.set(xlim=(x0 - side / 2, x0 + side / 2), ylim=(y0 + side / 2, y0 - side / 2))
    a.plot(
        [x0 - 0.45 * side, x0 - 0.45 * side + 1000],
        [y0 + 0.44 * side] * 2,
        c="#292336",
        lw=1.7,
    )
    for q, (x, s) in enumerate(
        [(3, "H&E"), (44.5, "CD8 effector score"), (86, "Inferred compartments")]
    ):
        label(f, x + 19.5, y + 6.1, s, 6.8)
    for xx, val, lim, pal in [
        (44.5, yp[:, CD], (vmin, vmax), cmap),
        (
            86,
            np.where(inside, 2, np.where(ring, 1, 0)),
            (0, 2),
            mc.ListedColormap(["#D9DAE2", violet, dark]),
        ),
    ]:
        a = pathfig(f, xx, y + 9, 39, 39)
        a.scatter(
            *xy[sel].T,
            c=val[sel],
            s=(110 * 102 / side) ** 2,
            cmap=pal,
            vmin=lim[0],
            vmax=lim[1],
            marker="s",
            lw=0,
            rasterized=True,
        )
        a.set(
            xlim=(x0 - side / 2, x0 + side / 2),
            ylim=(y0 + side / 2, y0 - side / 2),
            aspect="equal",
        )


def fig4():
    f = canvas(112)
    ex = chosen()
    v = np.concatenate(
        [np.load(P / "maps" / (t.slide + ".npz"))["context"][:, CD] for t in ex]
    )
    lo, hi = np.quantile(v, [0.02, 0.98])
    plotcase(f, ex[0], 3.5, "a", "Lower", lo, hi)
    plotcase(f, ex[1], 55, "b", "Higher", lo, hi)
    title(f, 130, 3.5, "c", "Patient-level correlations")
    tc = table("tcga_linked.csv")
    a = panel(f, 148, 10, 39, 34, None)
    matrix_plot(a, tc[GEOM], ["IEI", "Slope", "CAF", "Dim.", "P / A"])
    title(f, 130, 55, "d", "External distribution")
    a = panel(f, 146, 65, 39, 30, "y")
    ext = table("cptac_linked.csv")
    for g, c, k in [(tc, dark, "TCGA"), (ext, violet, "CPTAC")]:
        vals = np.sort(g.IEI.dropna().values)
        a.step(
            vals,
            np.arange(1, len(vals) + 1) / len(vals),
            where="post",
            color=c,
            label=k,
            lw=1.25,
        )
    a.set(
        xlabel="Predicted IEI",
        ylabel="Cumulative fraction",
        ylim=(0, 1.02),
        yticks=[0, 0.5, 1],
    )
    a.xaxis.set_major_locator(mt.MaxNLocator(3))
    a.legend(loc="lower right", fontsize=6.2)
    txt(f, 4, 108, "1 mm bar", fontsize=6.5)
    txt(f, 28, 108, "CD8 score", fontsize=6.5)
    a = panel(f, 50, 106.6, 21, 2.7, None)
    a.imshow(np.linspace(0, 1, 160)[None, :], cmap=cmap, aspect="auto")
    a.axis("off")
    txt(f, 48, 108, f"{lo:.2f}", ha="right", fontsize=6.2)
    txt(f, 72, 108, f"{hi:.2f}", fontsize=6.2)
    for j, (t, c) in enumerate(
        [
            ("Epithelial region", dark),
            ("Outer band", violet),
            ("Other tissue", "#D9DAE2"),
        ]
    ):
        x = 87 + 32 * j
        line(f, x, 108, x + 4, 108, lw=3, color=c)
        txt(f, x + 5.5, 108, t, fontsize=6.5)
    save(f, "Fig4_transfer")


def scatter_bulk(a, tc, k, l, lab, ylab):
    v = tc[[k, l]].dropna()
    x = v[k].to_numpy()
    y = v[l].to_numpy()
    a.scatter(x, y, s=7, lw=0.14, ec=dark, fc=violet, alpha=0.55, rasterized=True)
    aa = pd.DataFrame(dict(x=x, y=y))
    a1 = aa.groupby(pd.qcut(x, 8, duplicates="drop"), observed=True)[
        ["x", "y"]
    ].median()
    a.plot(a1.x, a1.y, c=graphite, marker="o", lw=0.95, ms=2.7)
    a.set(xlabel=lab, ylabel=ylab)
    a.xaxis.set_major_locator(mt.MaxNLocator(4))
    a.yaxis.set_major_locator(mt.MaxNLocator(5))
    a.text(
        0.04,
        0.92,
        "Spearman ρ = %.2f" % spearmanr(x, y).statistic,
        transform=a.transAxes,
        fontsize=6.7,
        bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85),
    )


def hrplot(a, frame, order, labs):
    a.axvline(1, c=graphite, ls="--", lw=0.6)
    lo = 0.70
    hi = 1.42
    for i, k in enumerate(order):
        for j, (ep, c) in enumerate([("OS", dark), ("PFI", violet)]):
            b = frame[(frame.model == k) & (frame.endpoint == ep)]
            if len(b) == 0:
                continue
            b = b.iloc[0]
            forest(
                a,
                b.HR,
                b.lo,
                b.hi,
                i + (-0.13 if not j else 0.13),
                c,
                "o" if not j else "s",
                not j,
            )
            lo = min(lo, b.lo * 0.96)
            hi = max(hi, b.hi * 1.04)
    a.set_xscale("log")
    ticks = [
        t
        for t in [0.25, 0.5, 0.7, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0, 3.0, 4.0]
        if lo <= t <= hi
    ]
    if len(ticks) > 6:
        ticks = [t for t in [0.25, 0.5, 0.8, 1, 1.4, 2.0, 3.0, 4.0] if lo <= t <= hi]
    if hi / lo > 5:
        ticks = [
            t
            for t in [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
            if lo <= t <= hi
        ]
    if hi / lo > 30:
        ticks = ticks[::2]
    a.set(
        xticks=ticks,
        xticklabels=[f"{t:g}" for t in ticks],
        xlim=(lo, hi),
        yticks=range(len(order)),
        yticklabels=labs,
        ylim=(len(order) - 0.5, -0.55),
        xlabel="Hazard ratio per s.d. of IEI",
    )
    a.xaxis.set_minor_locator(mt.NullLocator())


def fig5():
    f = canvas(119)
    tc = table("tcga_linked.csv")
    b = table("cox.csv")
    b = b[b.term == "IEI"]
    title(f, 2, 3.6, "a", "Predicted total vs bulk RNA")
    title(f, 66, 3.6, "b", "Interface vs bulk RNA")
    title(f, 129, 3.6, "c", "Interface vs deconvolution")
    for j, (k, l, x, y) in enumerate(
        [
            ("mean_cd8", "bulk_cd8", "Mean CD8 score", "Bulk CD8 signature"),
            ("IEI", "bulk_cd8", "Predicted IEI", "Bulk CD8 signature"),
            ("IEI", "T_cell", "Predicted IEI", "NNLS T-cell coefficient"),
        ]
    ):
        a = panel(f, 16 + 63 * j, 10, 44, 34)
        scatter_bulk(a, tc, k, l, x, y)
    title(f, 2, 61, "d", "Sequential adjustment")
    title(f, 99, 61, "e", "Subgroups and sensitivity")
    key(
        f,
        ["OS", "PFI"],
        [dark, violet],
        153,
        61,
        16,
        symbols=["o", "s"],
        fills=[True, False],
    )
    a = panel(f, 41, 68, 50, 38, "x")
    hrplot(
        a,
        b[b.cohort == "TCGA"],
        ["Unadjusted", "Clinical", "Treatment", "Bulk", "Full", "Total and geometry"],
        [
            "IEI alone",
            "Clinical",
            "Clinical + RT",
            "Clinical + bulk",
            "Clinical + RT + bulk",
            "Clinical + bulk + means",
        ],
    )
    a = panel(f, 137, 68, 48, 38, "x")
    hrplot(
        a,
        b,
        ["HPV Positive", "HPV Negative", "Stratified", "External IEI"],
        ["HPV positive", "HPV negative", "Stage and RT strata", "CPTAC external"],
    )
    save(f, "Fig5_orthogonal")


def km(f, x, ep, tc, st):
    a = panel(f, x + 12.7, 13, 45.5, 33)
    d = tc[(tc[ep + "_days"] > 0) & tc[ep].notna()]
    for j, (name, c) in enumerate(
        zip(["Low", "Middle", "High"], [silver, violet, dark])
    ):
        q = d[d.tertile == name]
        t = q[ep + "_days"] / 365.25
        fit = KaplanMeierFitter().fit(t, q[ep])
        s = fit.survival_function_.iloc[:, 0]
        a.step(s.index, s, where="post", lw=1.15, color=c)
        for k in range(6):
            label(
                f,
                x + 12.7 + k * 9.1,
                56 + j * 3.45,
                str(int((t >= k).sum())),
                6.1,
                color=c if j else graphite,
            )
        txt(
            f,
            x + 1,
            56 + j * 3.45,
            ["Low", "Mid", "High"][j],
            fontsize=6.1,
            color=c if j else graphite,
        )
    a.set(
        xlim=(0, 5),
        ylim=(0, 1.02),
        xticks=np.arange(6),
        yticks=[0, 0.25, 0.5, 0.75, 1],
        ylabel="Survival probability" if ep == "OS" else "Event-free probability",
    )
    a.text(
        0.04,
        0.07,
        "Log-rank P = %.3f" % st.loc[st.endpoint == ep, "logrank_p"].iloc[0],
        transform=a.transAxes,
        fontsize=6.3,
    )
    label(f, x + 35.5, 67, "Time (years) and patients at risk", 6.4)


def fig6():
    f = canvas(132)
    tc = table("tcga_linked.csv")
    st = table("km_summary.csv")
    a0 = table("survival_performance.csv")
    z = table("decision_curve.csv")
    title(f, 1.7, 3.6, "a", "Overall survival")
    title(f, 64, 3.6, "b", "Progression-free interval")
    title(f, 128, 3.6, "c", "Three-year decision curves")
    key(
        f,
        ["Low IEI", "Middle IEI", "High IEI"],
        [silver, violet, dark],
        24,
        9,
        28,
        symbols=["", "", ""],
    )
    km(f, 2, "OS", tc, st)
    km(f, 64, "PFI", tc, st)
    tag = ["Clinical", "Clinical + bulk", "Clinical + bulk + geometry"]
    cs = [silver, violet, dark]
    a = panel(f, 141, 13, 44, 37)
    q = z[z.endpoint == "OS"]
    for mode, c, ls in zip(tag, cs, ["--", ":", "-"]):
        w = q[q.model == mode]
        a.plot(w.threshold, w.net_benefit, lw=1.2, c=c, ls=ls)
    a.plot(w.threshold, w.treat_all, ls="-.", lw=0.7, c=graphite)
    a.axhline(0, c=graphite, lw=0.6)
    a.set(
        ylim=(-0.09, max(0.35, q.net_benefit.max() + 0.02)),
        xlabel="Risk threshold",
        ylabel="Net benefit",
        xticks=[0.1, 0.3, 0.5, 0.7],
    )
    label(f, 160, 67, "OS  ·  dash-dot indicates treat all", 6.2)
    key(
        f,
        ["Clinical", "+ bulk", "+ bulk and geometry"],
        cs,
        125,
        60,
        18,
        symbols=["", "", ""],
        ls=["--", ":", "-"],
    )
    title(f, 2, 74, "d", "Time-dependent discrimination")
    title(f, 82, 74, "e", "Patient-level held-out concordance")
    a = panel(f, 15, 89, 60, 30)
    names = ["Clinical", "Clinical + bulk", "Clinical + bulk + geometry"]
    s = a0[a0.endpoint == "OS"].set_index("model")
    for name, c, ls in zip(names, cs, ["--", ":", "-"]):
        a.plot(
            range(1, 6),
            [s.loc[name, "AUC" + str(365 * k)] for k in range(1, 6)],
            marker="o",
            mec=c,
            mfc="white",
            c=c,
            ms=3,
            lw=1.15,
            ls=ls,
        )
    a.set(xticks=range(1, 6), xlabel="Time (years)", ylabel="OS AUC")
    a.yaxis.set_major_locator(mt.MaxNLocator(4))
    key(
        f,
        ["Clinical", "+ bulk", "+ bulk and geometry"],
        cs,
        5,
        82,
        21,
        symbols=["", "", ""],
        ls=["--", ":", "-"],
    )
    order = [
        "Clinical",
        "Bulk only",
        "Morphology MIL",
        "Slide means",
        "Geometry",
        "Clinical + bulk",
        "Clinical + bulk + IEI",
        "Clinical + bulk + geometry",
    ]
    labs = [
        "Clinical",
        "Bulk only",
        "Image MIL",
        "Slide means",
        "Geometry",
        "Clinical + bulk",
        "Clinical + bulk + IEI",
        "Clinical + bulk + geometry",
    ]
    a = panel(f, 126, 82, 59, 37, "x")
    a.axvline(0.5, c=graphite, ls="--", lw=0.55)
    for j, (ep, c) in enumerate([("OS", dark), ("PFI", violet)]):
        for i, m in enumerate(order):
            w = a0[(a0.endpoint == ep) & (a0.model == m)].iloc[0]
            forest(
                a,
                w.C,
                w.lo,
                w.hi,
                i + (-0.14 if j == 0 else 0.14),
                c,
                "o" if j == 0 else "s",
                j == 0,
            )
    key(
        f,
        ["OS", "PFI"],
        [dark, violet],
        155,
        74,
        15,
        symbols=["o", "s"],
        fills=[True, False],
    )
    a.set(
        yticks=range(len(labs)), yticklabels=labs, ylim=(7.6, -0.6), xlabel="Harrell C"
    )
    a.tick_params(axis="y", labelsize=6.3)
    a.xaxis.set_major_locator(mt.MaxNLocator(5))
    save(f, "Fig6_outcomes")


def fig7():
    f = canvas(109)
    title(f, 2, 3.5, "a", "Stain normalization")
    title(f, 101, 3.5, "b", "Whole-slide quality control")
    row = chosen()[0]
    rgb = cv2.imread("data/raw/slide/" + row.slide + ".png")[:, :, ::-1]
    xy = np.load(P / "maps" / (row.slide + ".npz"))["xy"] / row.mpp
    center = xy[((xy - np.median(xy, 0)) ** 2).sum(1).argmin()].round().astype(int)
    w = round(675 / row.mpp)
    x, y = center
    patch = rgb[max(0, y - w) : y + w, max(0, x - w) : x + w]
    W, _ = macenko(rgb)
    norm = (
        np.exp((np.log((patch.astype("f") + 1) / 256) @ W).clip(-6, 0)) * 255
    ).astype("u1")
    for i, (p, lab) in enumerate([(patch, "Original"), (norm, "Macenko")]):
        a = pathfig(f, 1.5 + 46 * i, 9, 45, 37)
        a.imshow(p)
        label(f, 24 + 46 * i, 50, lab, 6.8)
    qq = (
        table("slide_geometry.csv.gz")
        .query("model=='context' and width==100 and q==.5")
        .copy()
    )
    t = qq[qq.cohort == "TCGA"]
    r = t.loc[(t.ink / t.tissue).idxmax()]
    raw = cv2.imread("data/raw/slide/" + r.slide + ".png")[:, :, ::-1]
    pix, counts = qc_grid(raw, r.mpp)
    assert len(pix) == int(r.kept)
    # Show the retained locations next to the unmodified slide at the same orientation.
    a = pathfig(f, 105, 8, 35, 39)
    a.imshow(raw)
    label(f, 122.5, 50, "Ink-marked slide", 6.7)
    a = pathfig(f, 144, 8, 35, 39)
    a.imshow(raw, alpha=0.24)
    a.scatter(*pix.T, fc=dark, s=0.48, lw=0, alpha=0.92, rasterized=True)
    a.set_xlim(0, raw.shape[1])
    a.set_ylim(raw.shape[0], 0)
    label(f, 161.5, 50, "Retained centres", 6.7)
    title(f, 2, 58, "c", "Effective pixel spacing")
    title(f, 64, 58, "d", "Tissue exclusions")
    title(f, 128, 58, "e", "Transfer across studies")
    for i, (k, lab) in enumerate(
        [("mpp", "Pixel spacing (µm)"), ("exclusion", "Flagged tissue (%)")]
    ):
        a = panel(f, 15.8 + i * 62, 68, 41.5, 31)
        qq["exclusion"] = 100 * (1 - qq.kept / qq.tissue)
        rng = np.random.default_rng(512)
        for j, coh in enumerate(["TCGA", "CPTAC"]):
            values = qq.loc[qq.cohort == coh, k]
            a.scatter(
                j + rng.uniform(-0.17, 0.17, len(values)),
                values,
                fc=[violet, graphite][j],
                alpha=0.45,
                s=3,
                lw=0,
            )
            a.plot([j - 0.21, j + 0.21], [values.median()] * 2, lw=1.8, color=ink)
        a.set(
            xlim=(-0.5, 1.5), xticks=[0, 1], xticklabels=["TCGA", "CPTAC"], ylabel=lab
        )
        a.yaxis.set_major_locator(mt.MaxNLocator(4))
    d = table("expression_summary.csv").query("model=='context' and platform=='V'")
    a = panel(f, 150, 68, 36, 31, "x")
    a.axvline(0, c=graphite, ls="--", lw=0.5)
    for i, k in enumerate(["HVG", "Epithelium", "myCAF", "CD8_effector"]):
        for j, src in enumerate(["donor", "cohort"]):
            v = d[(d.test == src) & (d.metric == k)].iloc[0]
            forest(
                a,
                v.median_r,
                v.lo,
                v.hi,
                i + (-0.13 if j == 0 else 0.13),
                [dark, violet][j],
                ["o", "s"][j],
            )
    a.set(
        yticks=range(4),
        yticklabels=["Genes", "Epithelium", "myCAF", "CD8"],
        ylim=(3.6, -0.6),
        xlabel="Pearson r",
    )
    a.xaxis.set_major_locator(mt.MaxNLocator(4))
    key(
        f,
        ["Donor", "Study"],
        [dark, violet],
        144,
        63.5,
        19,
        symbols=["o", "s"],
        fills=[True, True],
    )
    save(f, "FigS1_quality")


if __name__ == "__main__":
    for k in sys.argv[1:] or ["4", "5", "6", "7"]:
        globals()["fig" + k]()
