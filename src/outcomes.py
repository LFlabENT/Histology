"""Survival analyses. Lock molecular model and geometry before linking outcomes."""

from geometry import *
from device import torch, lock_gpu
from torch import nn
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import proportional_hazard_test, multivariate_logrank_test
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.stats import mannwhitneyu, ks_2samp
from statsmodels.stats.multitest import multipletests
import warnings, itertools, traceback

BASE = ["age", "male", "stage", "site", "smoking", "hpv"]
AX = ["age", "male", "stage"]
BULK = ["T_cell", "bulk_cd8"]
MEAN = ["mean_cd8", "mean_CAF", "epithelial_mean"]
MATS = Path("data/processed/maps")


def merge():
    g = pd.read_csv(R / "patient_geometry.csv.gz")
    sel = g[(g.model == "context") & (g.q == 0.5) & (g.width == 100)]
    a = pd.read_csv(R / "tcga_clinical.csv").merge(
        pd.read_csv(R / "bulk_nnls.csv"), on="case", how="left", validate="1:1"
    )
    b = pd.read_csv(R / "cptac_clinical.csv")
    tc = sel[sel.cohort == "TCGA"].merge(a, on="case", how="left", validate="1:1")
    ext = sel[sel.cohort == "CPTAC"].merge(b, on="case", how="left", validate="1:1")
    for x in [tc, ext]:
        x["tertile"] = pd.qcut(x.IEI, 3, labels=["Low", "Middle", "High"])
    tc.to_csv(R / "tcga_linked.csv", index=False)
    ext.to_csv(R / "cptac_linked.csv", index=False)
    return tc, ext, g


def matrix(x, keys, train=None):
    # Integer stage (one AJCC group), age in decades, continuous variables per 1 SD.
    if train is None:
        train = x.index
    z = pd.DataFrame(index=x.index)
    for k in keys:
        if k in ["smoking", "site", "hpv", "radiation"]:
            base = {
                "smoking": "Never",
                "site": "Oral",
                "hpv": "Negative",
                "radiation": "No",
            }[k]
            for u in sorted(set(x[k].dropna()) - {base}):
                z[k + "_" + u] = (x[k] == u).astype(float)
        elif k == "interaction":
            z[k] = (x.hpv == "Positive").astype(float) * z["IEI"]
        elif k == "age":
            z[k] = x[k].fillna(x.loc[train, k].median()) / 10
        elif k in ["male", "stage"]:
            z[k] = x[k]
        else:
            v = x[k].fillna(x.loc[train, k].median())
            z[k] = (v - v.loc[train].mean()) / max(v.loc[train].std(), 1e-9)
    return z.loc[:, z.loc[train].std() > 1e-6].astype(float)


def eligible(x, endpoint, bulk=False):
    keep = x[endpoint].isin([0, 1]) & (x[endpoint + "_days"] > 0)
    if bulk:
        keep &= x[BULK].notna().all(1)
    return x[keep].reset_index(drop=True)


def tab1(tc):
    rows = []
    for t, d in [
        ("All", tc),
        *[(s, tc[tc.tertile == s]) for s in ["Low", "Middle", "High"]],
    ]:
        r = {"group": t, "n": len(d)}
        for k in ["age", "IEI", "mean_cd8", "T_cell", "mpp"]:
            for i, j in zip(["q1", "median", "q3"], [0.25, 0.5, 0.75]):
                r[k + "_" + i] = d[k].quantile(j)
        for k in ["hpv", "site", "radiation", "smoking", "stage"]:
            for value in sorted(tc[k].dropna().unique()):
                r[k + "_" + str(value)] = int((d[k] == value).sum())
        for ep in ["OS", "PFI"]:
            r[ep + "_n"] = len(eligible(d, ep))
            r[ep + "_events"] = int(d[ep].sum())
        r.update(
            male=d.male.sum(),
            age_missing=d.age.isna().sum(),
            bulk_n=d.T_cell.notna().sum(),
        )
        rows.append(r)
    pd.DataFrame(rows).to_csv(R / "table1.csv", index=False)


def cox(d, ep, keys, label, cohort="TCGA", ph=True, penalty=0.0, strata=None):
    z = matrix(d, keys)
    if strata is not None:
        for col in strata:
            z = z.drop(columns=[k for k in z if k == col or k.startswith(col + "_")])
            z[col] = d[col].astype(str)
    z["time"] = d[ep + "_days"]
    z["event"] = d[ep]
    mod = CoxPHFitter(penalizer=penalty).fit(z, "time", "event", strata=strata)
    t = mod.summary
    test = (
        proportional_hazard_test(mod, z, time_transform="rank").summary.p if ph else {}
    )
    return [
        dict(
            cohort=cohort,
            endpoint=ep,
            model=label,
            term=k,
            n=len(d),
            events=int(d[ep].sum()),
            HR=b["exp(coef)"],
            lo=b["exp(coef) lower 95%"],
            hi=b["exp(coef) upper 95%"],
            p=b.p,
            PH_p=test.get(k, np.nan),
            penalty=penalty,
        )
        for k, b in t.iterrows()
    ]


def assoc(tc, ext, g):
    rows = []
    rng = np.random.default_rng(126)
    for k in ["mean_cd8", "IEI", "barrier", "sharpness", "dimension", "perimeter_area"]:
        for l in ["T_cell", "bulk_cd8", "bulk_t", "CD8A"]:
            x = tc[[k, l]].dropna().to_numpy()
            r, p = spearmanr(*x.T)
            from scipy.stats import rankdata

            s = rankdata(x[rng.integers(0, len(x), (1000, len(x)))], axis=1)
            s -= s.mean(1, keepdims=True)
            boot = (s[:, :, 0] * s[:, :, 1]).sum(1) / np.sqrt(
                np.prod((s * s).sum(1), axis=1)
            )
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append(dict(image=k, bulk=l, n=len(x), rho=r, p=p, lo=lo, hi=hi))
    df = pd.DataFrame(rows)
    df["BH"] = multipletests(df.p, method="fdr_bh")[1]
    df.to_csv(R / "bulk_concordance.csv", index=False)
    rows = []
    for field in GEOM + MEAN + ["mpp"]:
        for key, xx, yy in [
            ("CPTAC_TCGA", ext, tc),
            (
                "HPV_positive_negative",
                tc[tc.hpv == "Positive"],
                tc[tc.hpv == "Negative"],
            ),
        ]:
            x, y = xx[field].dropna(), yy[field].dropna()
            u = mannwhitneyu(x, y)
            ks = ks_2samp(x, y)
            rows.append(
                dict(
                    contrast=key,
                    metric=field,
                    n1=len(x),
                    n2=len(y),
                    median1=x.median(),
                    median2=y.median(),
                    p=u.pvalue,
                    rank_biserial=2 * u.statistic / len(x) / len(y) - 1,
                    KS=ks.statistic,
                    KS_p=ks.pvalue,
                )
            )
    df = pd.DataFrame(rows)
    df["BH"] = multipletests(df.p, method="fdr_bh")[1]
    df.to_csv(R / "distributions.csv", index=False)
    rows = []
    km = []
    for ep in ["OS", "PFI"]:
        d = eligible(tc, ep)
        db = eligible(tc, ep, True)
        print(ep, len(d), len(db), d[ep].sum(), flush=True)
        for code, keys, dat in [
            ("Unadjusted", ["IEI"], d),
            ("Clinical", BASE + ["IEI"], d),
            ("Treatment", BASE + ["radiation", "IEI"], d),
            ("Bulk", BASE + BULK + ["IEI"], db),
            ("Full", BASE + ["radiation"] + BULK + ["IEI"], db),
            ("Total and geometry", BASE + BULK + MEAN + ["IEI"], db),
            ("Joint geometry", BASE + BULK + GEOM, db),
        ]:
            rows.extend(cox(dat, ep, keys, code))
        # Prespecified sensitivity avoids proportionality assumptions for radiation and stage.
        rows.extend(
            cox(
                db,
                ep,
                BASE + BULK + ["radiation", "IEI"],
                "Stratified",
                strata=["stage", "radiation"],
            )
        )
        known = d[d.hpv != "Unknown"].reset_index(drop=True)
        rows.extend(cox(known, ep, BASE + ["IEI", "interaction"], "HPV interaction"))
        for hpv in ["Positive", "Negative"]:
            m = known[known.hpv == hpv].reset_index(drop=True)
            rows.extend(cox(m, ep, AX + ["IEI"], "HPV " + hpv))
        lr = multivariate_logrank_test(d[ep + "_days"], d.tertile, d[ep])
        for group in ["Low", "Middle", "High"]:
            z = d[d.tertile == group]
            model = KaplanMeierFitter().fit(z[ep + "_days"], z[ep])
            km.append(
                dict(
                    endpoint=ep,
                    group=group,
                    n=len(z),
                    events=z[ep].sum(),
                    logrank_p=lr.p_value,
                    survival_3y=model.predict(1095),
                )
            )
    e = eligible(ext, "OS")
    print("CPTAC", len(e), e.OS.sum(), flush=True)
    for k in GEOM:
        rows += cox(e, "OS", AX + [k], "External " + k, "CPTAC")
    rows += cox(e, "OS", ["IEI"], "Unadjusted", "CPTAC")
    df = pd.DataFrame(rows)
    df["PH_BH"] = np.nan
    for _, b in df.groupby(["endpoint", "cohort", "model"]):
        df.loc[b.index, "PH_BH"] = multipletests(b.PH_p, method="fdr_bh")[1]
    df.to_csv(R / "cox.csv", index=False)
    pd.DataFrame(km).to_csv(R / "km_summary.csv", index=False)
    print(
        df.query("term=='IEI' and model in ['Full','External IEI','Clinical']")[
            ["cohort", "endpoint", "model", "HR", "lo", "hi", "p", "PH_p"]
        ]
        .round(3)
        .to_string(index=False)
    )
    sensitivity = []
    a = tc.drop(columns=GEOM + MEAN + ["mpp", "model", "q", "width", "sites", "cohort"])
    for (mode, q, w), block in g[g.cohort == "TCGA"].groupby(["model", "q", "width"]):
        t = a.merge(block, on="case", validate="1:1")
        for ep in ["OS", "PFI"]:
            d = eligible(t, ep, True)
            out = cox(d, ep, BASE + BULK + ["IEI"], "Sensitivity", ph=False)
            sensitivity.extend(
                dict(model_type=mode, q=q, width=w, **b)
                for b in out
                if b["term"] == "IEI"
            )
    pd.DataFrame(sensitivity).to_csv(R / "survival_sensitivity.csv", index=False)


class MIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Sequential(
            nn.Linear(384, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.3)
        )
        self.att = nn.Sequential(nn.Linear(48, 16), nn.Tanh(), nn.Linear(16, 1))
        self.fn = nn.Linear(48, 1)

    def forward(self, x):
        v = self.emb(x)
        a = self.att(v).softmax(1)
        return self.fn((a * v).sum(1)).flatten()


def mil_fit(bags, d, tr, te, ep, dev, seed):
    torch.manual_seed(seed)
    ix = np.argsort(-d.loc[tr, ep + "_days"].values)
    idx = tr[ix]
    e = torch.tensor(d.loc[idx, ep].values, dtype=torch.float32, device=dev)
    t = d.loc[idx, ep + "_days"].to_numpy()
    risk = torch.tensor(t[None, :] >= t[:, None], device=dev)
    a = bags[idx]
    avg = a.mean((0, 1))
    sd = a.std((0, 1)).clamp(min=0.04)
    a = (a - avg) / sd
    model = MIL().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.055)
    for _ in range(36):
        z = model(a)
        loss = (
            -(z - torch.logsumexp(z[None, :].masked_fill(~risk, -torch.inf), 1)) * e
        ).sum() / e.sum() + 0.02 * z.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        r = model((bags - avg) / sd).cpu().numpy()
    return r


def load_bags(d, dev):
    bags = {}
    for path in sorted(MATS.glob("*.npz")):
        if path.name.startswith("C3"):
            continue
        with np.load(path) as z:
            bags.setdefault(str(z["case"]), []).append(z["bag"].astype("f"))
    arr = []
    for case in d.case:
        vals = np.vstack(bags[case])
        arr.append(vals[np.linspace(0, len(vals) - 1, 256).astype(int)])
    return torch.tensor(np.stack(arr), device=dev)


HORIZONS = [365, 730, 1095, 1460, 1825]


def oof(tc, dev):
    allrows = []
    nested = []
    for ep in ["OS", "PFI"]:
        d = eligible(tc, ep, True)
        bags = load_bags(d, dev)
        configs = {
            "Clinical": BASE,
            "Bulk only": BULK,
            "Morphology MIL": ["mil"],
            "Slide means": MEAN,
            "Geometry": GEOM,
            "Clinical + bulk": BASE + BULK,
            "Clinical + IEI": BASE + ["IEI"],
            "Clinical + bulk + IEI": BASE + BULK + ["IEI"],
            "Clinical + bulk + geometry": BASE + BULK + GEOM,
            "Clinical + means": BASE + MEAN,
            "Clinical + MIL": BASE + ["mil"],
            "Clinical + MIL + geometry": BASE + ["mil"] + GEOM,
            "MIL + geometry": ["mil"] + GEOM,
        }
        strat = d[ep].astype(int).astype(str) + "_" + d.hpv
        if strat.value_counts().min() < 5:
            strat = d[ep]
        for k, (tr, te) in enumerate(
            StratifiedKFold(5, shuffle=True, random_state=137).split(d, strat)
        ):
            assert set(d.case[tr]).isdisjoint(set(d.case[te]))
            # Cross-fit the morphology risk for the second-stage Cox regression.
            mil = np.full(len(d), np.nan)
            held = []
            for j, (ii, jj) in enumerate(
                StratifiedKFold(3, shuffle=True, random_state=683 + k).split(
                    tr, d.loc[tr, ep]
                )
            ):
                a0, b0 = tr[ii], tr[jj]
                r = mil_fit(bags, d, a0, b0, ep, dev, 289 + 3 * k + j)
                r = (r - r[a0].mean()) / r[a0].std().clip(0.0001)
                mil[b0] = r[b0]
                held.append(r[te])
                nested.append(
                    dict(
                        endpoint=ep,
                        outer=k,
                        inner=j,
                        train=" ".join(d.case[a0]),
                        validation=" ".join(d.case[b0]),
                        test=" ".join(d.case[te]),
                    )
                )
            mil[te] = np.mean(held, axis=0)
            assert np.isfinite(mil).all()
            d["mil"] = mil
            for model, keys in configs.items():
                x = matrix(d, keys, tr)
                a = x.loc[tr].copy()
                a["t"] = d.loc[tr, ep + "_days"]
                a["e"] = d.loc[tr, ep]
                fit = CoxPHFitter(penalizer=0.035).fit(a, "t", "e")
                risk = fit.predict_log_partial_hazard(x.loc[te]).values
                prob = (
                    1
                    - fit.predict_survival_function(x.loc[te], times=HORIZONS).values.T
                )
                for i, j in enumerate(te):
                    r = dict(
                        case=d.case[j],
                        endpoint=ep,
                        fold=k,
                        model=model,
                        time=d[ep + "_days"][j],
                        event=d[ep][j],
                        risk=risk[i],
                    )
                    r.update({"p" + str(h): prob[i, l] for l, h in enumerate(HORIZONS)})
                    allrows.append(r)
            print("OOF", ep, k, len(te), flush=True)
    pd.DataFrame(nested).to_csv(R / "mil_folds.csv", index=False)
    out = pd.DataFrame(allrows)
    out.to_csv(R / "survival_oof.csv.gz", index=False)


def evaluate():
    z = pd.read_csv(R / "survival_oof.csv.gz")
    rng = np.random.default_rng(711)
    scores = []
    dca = []
    incs = []
    for ep, a in z.groupby("endpoint"):
        a = a.sort_values("case")
        d = a[a.model == "Clinical"]
        n = len(d)
        t = d.time.to_numpy()
        e = d.event.to_numpy()
        # Paired resampling of patients with fixed out-of-fold scores.
        B = rng.multinomial(n, np.ones(n) / n, size=1000).astype(float)
        den = ((t[:, None] < t[None, :]) & (e[:, None] == 1)).astype(float)
        dist = lambda arr: (B @ arr * B).sum(1)
        dc = dist(den)
        km = KaplanMeierFitter().fit(t, 1 - e)
        gt = np.asarray(km.predict(np.maximum(t - 0.001, 0))).clip(0.03, 1)
        base = a[a.model == "Clinical + bulk"]
        bank = {}
        boot = {}
        for model, q in a.groupby("model"):
            assert np.array_equal(q.case, d.case)
            s = q.risk.values
            delta = s[:, None] - s[None, :]
            num = den * ((delta > 0) + 0.5 * (delta == 0))
            c = num.sum() / den.sum()
            cb = dist(num) / dc
            lo, hi = np.percentile(cb, [2.5, 97.5])
            bank[model] = c
            boot[model] = cb
            rr = dict(
                endpoint=ep, model=model, n=n, events=int(e.sum()), C=c, lo=lo, hi=hi
            )
            for h in HORIZONS:
                dj = (t <= h) & (e == 1)
                ctrl = t > h
                w = dj / gt + ctrl / max(0.03, float(km.predict(h)))
                p = q["p" + str(h)].to_numpy()
                p0 = base["p" + str(h)].to_numpy()
                rr["AUC" + str(h)] = roc_auc_score(dj, p, sample_weight=w)
                rr["Brier" + str(h)] = np.sum(w * (dj - p) ** 2) / n
                if h != 1095:
                    continue
                for u in np.arange(0.10, 0.71, 0.025):
                    f = p >= u
                    nb = (np.sum(w * f * dj) - np.sum(w * f * ctrl) * u / (1 - u)) / n
                    allpos = (np.sum(w * dj) - np.sum(w * ctrl) * u / (1 - u)) / n
                    dca.append(
                        dict(
                            endpoint=ep,
                            model=model,
                            threshold=u,
                            net_benefit=nb,
                            treat_all=allpos,
                        )
                    )
                if model not in ["Clinical + bulk + IEI", "Clinical + bulk + geometry"]:
                    continue
                diff = p - p0

                def contrast(q):
                    v = w * dj
                    z0 = w * ctrl
                    point = (v @ q) / v.sum() - (z0 @ q) / z0.sum()
                    vec = (B @ (v * q)) / (B @ v) - (B @ (z0 * q)) / (B @ z0)
                    return point, *np.percentile(vec, [2.5, 97.5])

                for k, value in [("IDI", diff), ("continuous NRI", np.sign(diff))]:
                    pt, l, u = contrast(value)
                    incs.append(
                        dict(
                            endpoint=ep, model=model, metric=k, estimate=pt, lo=l, hi=u
                        )
                    )
            scores.append(rr)
        for model in ["Clinical + bulk + IEI", "Clinical + bulk + geometry"]:
            delta = boot[model] - boot["Clinical + bulk"]
            l, u = np.percentile(delta, [2.5, 97.5])
            incs.append(
                dict(
                    endpoint=ep,
                    model=model,
                    metric="Delta C",
                    estimate=bank[model] - bank["Clinical + bulk"],
                    lo=l,
                    hi=u,
                )
            )
        for model, base_model in [
            ("Clinical + MIL + geometry", "Clinical + MIL"),
            ("MIL + geometry", "Morphology MIL"),
        ]:
            diff = boot[model] - boot[base_model]
            l, u = np.percentile(diff, [2.5, 97.5])
            incs.append(
                dict(
                    endpoint=ep,
                    model=model,
                    metric="Delta C",
                    estimate=bank[model] - bank[base_model],
                    lo=l,
                    hi=u,
                )
            )
    for row in incs:
        row["comparator"] = {
            "Clinical + MIL + geometry": "Clinical + MIL",
            "MIL + geometry": "Morphology MIL",
        }.get(row["model"], "Clinical + bulk")
    pd.DataFrame(scores).to_csv(R / "survival_performance.csv", index=False)
    pd.DataFrame(dca).to_csv(R / "decision_curve.csv", index=False)
    pd.DataFrame(incs).to_csv(R / "increment.csv", index=False)


if __name__ == "__main__":
    tc, ext, g = merge()
    print("linked", len(tc), len(ext), flush=True)
    tab1(tc)
    assoc(tc, ext, g)
    if "--associations" not in sys.argv:
        oof(tc, lock_gpu(0.12))
        evaluate()
