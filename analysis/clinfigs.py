"""Main figures 5-6."""

from mainfigs import *

TC, CP = pd.read_csv(T / "tcga_linked.csv"), pd.read_csv(T / "cptac_linked.csv")


def field(slide, mpp):
    from scipy.spatial import cKDTree

    z = np.load(f"data/processed/maps/{slide}.npz")
    xy = z["xy"].astype(float)
    y = z["context"]
    _, g = geometry(xy, y, qs=(0.5,), bands=(100,), return_map=True)
    i, d = g[0.5]
    ring = (d > 0) & (d <= 103)
    p = xy[ring][::3]
    x0, y0 = p[cKDTree(xy[ring]).query_ball_point(p, 2100, return_length=True).argmax()]
    return (
        xy,
        y[:, CD].astype(float),
        np.where(i, 2, np.where(ring, 1, 0)),
        (x0, y0, 4800),
    )


def chosen():
    b = pd.read_csv(T / "slide_geometry.csv.gz").query(
        "model=='context' and cohort=='TCGA' and q==.5 and width==100"
    )
    one = b[b.groupby("case").slide.transform("size") == 1]
    one = one[one.sites.between(*one.sites.quantile([0.25, 0.75]))]
    return [one.loc[(one.IEI - TC.IEI.quantile(q)).abs().idxmin()] for q in (0.1, 0.9)]


def hr(a, p, lo, hi, y, c, m="o", fill=True):
    forest(a, p, lo, hi, y, c, m, fill, 3.2)


def logx(a, lim, ticks):
    a.set_xscale("log")
    a.set(xlim=lim, xticks=ticks, xticklabels=[f"{t:g}" for t in ticks])
    a.xaxis.set_minor_locator(mt.NullLocator())
    a.axvline(1, color=AX, lw=0.5)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)


def fig5():
    f = canvas(120)
    ex = chosen()
    dat = [field(r.slide, r.mpp) for r in ex]
    v = np.concatenate([d[1] for d in dat])
    lim = np.quantile(v, [0.02, 0.98])
    h = 47
    letter(
        f,
        1.5,
        3.5,
        "a",
        "Predicted maps on two TCGA slides, near the 10th and 90th IEI percentiles",
    )
    for k, (r, (xy, cd, comp, wd)) in enumerate(zip(ex, dat)):
        y0 = 11 + k * 50.5
        g = pd.Series(np.r_[[0]])
        img = cv2.imread(f"data/raw/slide/{r.slide}.png")[:, :, ::-1]
        a = ax(f, 8, y0, h, h, True)
        a.imshow(
            img,
            extent=(0, img.shape[1] * r.mpp, img.shape[0] * r.mpp, 0),
            interpolation="lanczos",
        )
        a.set(xlim=(wd[0] - 2400, wd[0] + 2400), ylim=(wd[1] + 2400, wd[1] - 2400))
        a.plot(
            [wd[0] - 2250, wd[0] - 1250],
            [wd[1] + 2230] * 2,
            color="white",
            lw=2.6,
            solid_capstyle="butt",
        )
        a.plot(
            [wd[0] - 2250, wd[0] - 1250],
            [wd[1] + 2230] * 2,
            color=INK,
            lw=1.3,
            solid_capstyle="butt",
        )
        sel = (np.abs(xy - np.array(wd[:2])) < 2500).all(1)
        pit = np.median(np.diff(np.unique(np.round(xy[:, 0], 1))))
        hexes(
            ax(f, 57.5, y0, h, h),
            xy[sel],
            cd[sel],
            BLUES,
            lim,
            max(pit, 100),
            True,
            window=wd,
        )
        hexes(
            ax(f, 107, y0, h, h),
            xy[sel],
            comp[sel],
            COMP,
            (0, 2),
            max(pit, 100),
            True,
            window=wd,
        )
        txt(
            f,
            5,
            y0 + h / 2,
            f"{r.case}, IEI {r.IEI:.2f}".replace("-0.", "−0."),
            rotation=90,
            ha="center",
            fontsize=6,
        )
    for x, t in [
        (31.5, "H&E"),
        (81, "Predicted CD8"),
        (130.5, "Predicted compartments"),
    ]:
        txt(f, x, 8.6, t, ha="center")
    cbar(f, 69, 112, 24, 1.8, BLUES, [0, 1], [f"{lim[0]:.2f}", f"{lim[1]:.2f}"])
    key(
        f,
        98,
        113,
        [
            ("Epithelium", EPI, "s!", 1),
            ("Outer 100 µm", BAND, "s!", 1),
            ("Other", REST, "s!", 1),
        ],
        [23, 26],
    )
    A = pd.read_csv(N / "programme_contrast_sections.csv")
    A = A[A.program == "CD8_effector"].groupby("donor")[["truth", "pred"]].mean()
    letter(f, 156, 3.5, "b", "Range of IEI")
    a = ax(f, 164, 11, 15, 84)
    rng = np.random.default_rng(8)
    for i, (q, c, s) in enumerate(
        [(A.truth, MEAS, 9), (A.pred, PRED, 9), (TC.IEI, PRED, 2), (CP.IEI, PRED, 2)]
    ):
        a.scatter(
            i + rng.uniform(-0.26, 0.26, len(q)),
            q,
            s=s,
            color=c,
            alpha=0.85 if s > 5 else 0.4,
            lw=0,
            rasterized=len(q) > 50,
        )
        a.plot([i - 0.36, i + 0.36], [q.median()] * 2, color=INK, lw=1)
    a.axhline(0, color=NEUT, lw=0.5, zorder=0)
    a.set(xlim=(-0.6, 3.6), ylim=(-0.6, 1.2), yticks=[-0.5, 0, 0.5, 1], xticks=range(4))
    a.set_xticklabels(
        [
            "Visium, measured",
            "Visium, predicted",
            "TCGA, predicted",
            "CPTAC, predicted",
        ],
        rotation=90,
        fontsize=5.5,
    )
    f.set_size_inches(W / 25.4, f.mm / 25.4)
    save(f, "Fig5")


def fig6():
    f = canvas(128)
    C = pd.read_csv(T / "cox.csv").query("term=='IEI'")
    letter(f, 1.5, 3.5, "a", "Successive adjustment")
    a = ax(f, 32, 11, 50, 44)
    rows = [
        ("Unadjusted", "IEI alone"),
        ("Clinical", "Clinical"),
        ("Treatment", "Clinical, RT"),
        ("Bulk", "Clinical, bulk RNA"),
        ("Full", "Clinical, RT, bulk RNA"),
        ("Stratified", "Stratified baseline"),
        ("External IEI", "CPTAC"),
    ]
    for i, (m, _) in enumerate(rows):
        for ep, c, mk, fl, dy in [
            ("OS", MEAS, "o", 1, -0.15),
            ("PFI", MEAS, "s", 0, 0.15),
        ]:
            q = C[(C.model == m) & (C.endpoint == ep)]
            if len(q):
                q = q.iloc[0]
                hr(
                    a,
                    q.HR,
                    q.lo,
                    q.hi,
                    i + (dy if m != "External IEI" else 0),
                    c,
                    mk,
                    fl,
                )
    a.set(
        yticks=range(7),
        yticklabels=[b for _, b in rows],
        ylim=(6.6, -0.6),
        xlabel="Hazard ratio per s.d. of IEI",
    )
    logx(a, (0.62, 1.32), [0.7, 0.8, 1, 1.2])
    key(f, 48, 3.5, [("OS", MEAS, "o", 1), ("PFI", MEAS, "s", 0)], 12)
    letter(f, 92, 3.5, "b", "Omitting one tissue source at a time, OS")
    S = pd.read_csv(SENSITIVITY / "source_deletion.csv").query("endpoint=='OS'")
    al = S[S.omitted == "All"].iloc[0]
    S = (
        S[S.omitted != "All"]
        .sort_values("removed_events", ascending=False)
        .reset_index(drop=True)
    )
    a = ax(f, 103, 11, 75, 44)
    a.axhspan(al.lo, al.hi, color="#EDF1F5", lw=0)
    a.axhline(al.HR, color=MEAS, lw=0.8)
    a.axhline(1, color=AX, lw=0.5)
    for i, q in S.iterrows():
        c = PRED if i == 0 else SUB
        a.plot([i, i], [q.lo, q.hi], color=c, lw=0.8)
        a.plot(i, q.HR, "o", ms=3.2, color=c)
    a.set_yscale("log")
    a.set(
        ylim=(0.66, 1.28),
        yticks=[0.7, 0.8, 1, 1.2],
        yticklabels=["0.7", "0.8", "1", "1.2"],
        xlim=(-0.8, 25.8),
        xticks=[],
        xlabel="26 sources, by number of deaths contributed",
        ylabel="Hazard ratio per s.d. of IEI",
    )
    a.yaxis.set_minor_locator(mt.NullLocator())
    q = S.iloc[0]
    a.text(
        0.5,
        1.2,
        f"Largest source, {int(q.removed_events)} of {int(al.events)} deaths",
        fontsize=6,
        va="center",
        ha="left",
    )
    a.text(
        25.6,
        al.HR * 1.012,
        "All sources",
        fontsize=5.7,
        ha="right",
        va="bottom",
        color=INK,
        bbox=dict(fc="#EDF1F5", ec="none", pad=0.4),
    )
    letter(f, 1.5, 66, "c", "Same model, other programmes, OS")
    P = pd.read_csv(N / "programme_survival.csv")
    P = P[(P.endpoint == "OS") & (P.model == "Full")].sort_values("HR")
    a = ax(f, 32, 73, 50, 46)
    for i, (_, q) in enumerate(P.iterrows()):
        hr(a, q.HR, q.lo, q.hi, i, MEAS if q.program == "CD8_effector" else SUB)
        a.text(1.42, i, f"{q.BH:.2f}", fontsize=5.7, va="center", ha="right")
    a.text(1.42, -1.0, "Adjusted P", fontsize=5.7, va="center", ha="right", color=SUB)
    a.set(
        yticks=range(13),
        yticklabels=[LAB[p] for p in P.program],
        ylim=(12.6, -0.6),
        xlabel="Hazard ratio per s.d. of contrast",
    )
    logx(a, (0.68, 1.45), [0.7, 0.8, 1, 1.2])
    letter(f, 92, 66, "d", "Change in held-out concordance")
    I = pd.read_csv(T / "increment.csv").query("metric=='Delta C'")
    R = [
        (
            "Clinical + bulk",
            "Clinical + bulk + IEI",
            "IEI added to\nclinical and bulk RNA",
        ),
        (
            "Clinical + bulk",
            "Clinical + bulk + geometry",
            "Five measures added to\nclinical and bulk RNA",
        ),
        (
            "Clinical + MIL",
            "Clinical + MIL + geometry",
            "Five measures added to\nclinical and image model",
        ),
        ("Morphology MIL", "MIL + geometry", "Five measures added to\nimage model"),
    ]
    a = ax(f, 123, 73, 55, 46)
    for i, (c0, m, _) in enumerate(R):
        for ep, mk, fl, dy in [("OS", "o", 1, -0.13), ("PFI", "s", 0, 0.13)]:
            q = I[(I.model == m) & (I.endpoint == ep)].iloc[0]
            forest(a, q.estimate, q.lo, q.hi, i + dy, MEAS, mk, fl)
    a.axvline(0, color=AX, lw=0.5)
    a.set(
        yticks=range(4),
        yticklabels=[b for *_, b in R],
        ylim=(3.6, -0.6),
        xlim=(-0.085, 0.045),
        xticks=[-0.08, -0.04, 0, 0.04],
        xlabel="Change in Harrell's C",
    )
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    key(f, 152, 66, [("OS", MEAS, "o", 1), ("PFI", MEAS, "s", 0)], 12)
    save(f, "Fig6")


if __name__ == "__main__":
    for k in sys.argv[1:] or "56":
        globals()["fig" + k]()
