"""Donor-weighted contrasts. Isolate boundary, expression and slide-extent contributions."""

from geometry import *
from scipy.stats import wilcoxon, pearsonr
from statsmodels.stats.multitest import multipletests

rng = np.random.default_rng(211)


def ci(x, fun=np.median):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    idx = rng.integers(len(x), size=(2000, len(x)))
    return [fun(x), *np.percentile(fun(x[idx], axis=1), [2.5, 97.5])]


def summary():
    a = pd.read_csv(R / "expression_scores.csv.gz")
    a["test"] = np.where(a.fold == a.donor, "donor", "cohort")
    a["delta_mse"] = a.mse_mean - a.mse
    records = []
    by = []
    for (mode, platform, test), z in a.groupby(["model", "platform", "test"]):
        gene = z[z.kind == "gene"]
        prog = z[(z.kind == "program") & (z.program_size >= 2)]
        subsets = {
            "HVG" if platform == "V" else "Shared": gene[gene.hvg]
            if platform == "V"
            else gene,
            **{c: gene[gene.category == c] for c in CATEGORIES},
            **{n: prog[prog.name == n] for n in PROGRAMS},
            "Immune_stromal": prog[
                prog.name.isin(
                    [
                        "CD8_effector",
                        "Exhaustion",
                        "T_cell",
                        "IFN",
                        "Macrophage",
                        "myCAF",
                        "iCAF",
                        "EMT",
                        "Endothelium",
                    ]
                )
            ],
        }
        for label, dt in subsets.items():
            if len(dt) == 0:
                continue
            v = (
                dt.groupby(["donor", "section"])[
                    ["pearson", "spearman", "mse", "mse_mean"]
                ]
                .median()
                .groupby("donor")
                .mean()
                .dropna(subset=["pearson"])
            )
            if len(v) < 1:
                continue
            for w, b in v.iterrows():
                by.append(
                    dict(
                        model=mode,
                        platform=platform,
                        test=test,
                        metric=label,
                        donor=w,
                        **b.to_dict(),
                    )
                )
            m, l, h = ci(v.pearson)
            records.append(
                dict(
                    model=mode,
                    platform=platform,
                    test=test,
                    metric=label,
                    n=len(v),
                    median_r=m,
                    lo=l,
                    hi=h,
                    median_rho=v.spearman.median(),
                    mse=v.mse.mean(),
                    mse_baseline=v.mse_mean.mean(),
                    positive_donors=(v.pearson > 0).sum(),
                )
            )
    d = pd.DataFrame(records)
    d.to_csv(R / "expression_summary.csv", index=False)
    b = pd.DataFrame(by)
    b.to_csv(R / "expression_by_donor.csv", index=False)
    z = b[(b.test == "donor") & (b.platform == "V")].pivot(
        index="donor", columns=["model", "metric"], values="pearson"
    )
    tests = []
    main = z["context", "HVG"]
    for mode, metric in [
        ("context", "Immune_stromal"),
        ("context", "CD8_effector"),
        ("context", "myCAF"),
        ("context", "Epithelium"),
        ("raw", "HVG"),
        ("mse", "HVG"),
        ("patch", "HVG"),
        ("joint", "HVG"),
    ]:
        vals = (z[mode, metric] - main).dropna()
        avg, lo, hi = ci(vals)
        tests.append(
            dict(
                model=mode,
                metric=metric,
                versus="context HVG",
                n=len(vals),
                median_difference=avg,
                lower=lo,
                upper=hi,
                p=wilcoxon(vals).pvalue,
            )
        )
    u = pd.DataFrame(tests)
    u["BH"] = multipletests(u.p, method="fdr_bh")[1]
    u.to_csv(R / "expression_contrasts.csv", index=False)
    print(
        d.query(
            "test=='donor' and model=='context' and metric in ['HVG','Epithelium','CD8_effector','myCAF','Immune_stromal']"
        )[["metric", "median_r", "lo", "hi", "mse", "mse_baseline"]].round(3)
    )


def decomposition():
    meta = pd.read_csv("data/metadata/sections.csv").set_index("section")
    rows = []
    for p in sorted((F / "context").glob("*/GSM*.npz")):
        s = p.stem
        d = meta.loc[s].donor
        if d != p.parent.name:
            continue
        z = np.load(p)
        v = z["truth"]
        pred = z["pred"]
        xy = z["xy"]
        lat = lattice(xy)
        _, m = geometry(xy, v, True, (0.5,), (100,), lat, True)
        _, h = geometry(xy, pred, True, (0.5,), (100,), lat, True)
        a = m[0.5][0]
        b = h[0.5][0]
        dice = 2 * (a & b).sum() / (a.sum() + b.sum())

        def idx(t, e):
            x = v.copy()
            x[:, EP] = t[:, EP]
            x[:, CD] = e[:, CD]
            return geometry(xy, x, True, (0.5,), (100,), lat)[0]["IEI"]

        dim = geometry(xy, v, True, (0.5,), (100,), lat)[0]["dimension"]
        null = []
        for _ in range(50):
            t = v.copy()
            t[:, EP] = rng.permutation(v[:, EP])
            null.append(geometry(xy, t, True, (0.5,), (100,), lat)[0]["dimension"])
        rows.append(
            dict(
                section=s,
                donor=d,
                sites=len(xy),
                dice=dice,
                truth=idx(v, v),
                frozen=idx(pred, pred),
                true_boundary=idx(v, pred),
                true_immune=idx(pred, v),
                dimension=dim,
                null_dimension=np.mean(null),
            )
        )
    a = pd.DataFrame(rows)
    a.to_csv(R / "interface_error_sections.csv", index=False)
    d = a.groupby("donor").mean(numeric_only=True)
    out = []
    for k in ["frozen", "true_boundary", "true_immune", "null_dimension"]:
        x = d["dimension" if k == "null_dimension" else "truth"].values
        y = d[k].values
        sims = [icc(x[i], y[i]) for i in rng.integers(0, len(x), (2000, len(x)))]
        lo, hi = np.nanpercentile(sims, [2.5, 97.5])
        out.append(
            dict(
                variant=k,
                n=len(x),
                icc=icc(x, y),
                lo=lo,
                hi=hi,
                rho=spearmanr(x, y).statistic,
                mae=abs(x - y).mean(),
                median_dice=d.dice.median(),
            )
        )
    print(pd.DataFrame(out).round(3))
    pd.DataFrame(out).to_csv(R / "interface_error_summary.csv", index=False)


if __name__ == "__main__":
    summary()
    decomposition()
