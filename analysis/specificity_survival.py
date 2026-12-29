"""Post hoc: is the survival association specific to CD8? Same covariates, all programme contrasts, source control."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from reliability import *
from lifelines import CoxPHFitter
from statsmodels.stats.multitest import multipletests
from sensitivity import matrix, eligible, BASE, BULK

S = pd.read_csv(OUT / "slide_programme_contrast.csv")
pt = S.groupby("case")[PROGS].mean().add_prefix("c_").reset_index()
tc = pd.read_csv("results/tables/tcga_linked.csv").merge(pt, on="case", validate="1:1")
cnt = S.groupby("case").agg(total=("sites", "sum"), nslides=("slide", "size"))
tc = tc.join(cnt, on="case")
tc["log_count"] = np.log(tc.total)
tc["multiple"] = (tc.nslides > 1).astype(int)
tc["tss"] = tc.case.str.split("-").str[1]
rows = []
for ep in ["OS", "PFI"]:
    d = eligible(tc, ep, True)
    top = d.tss.value_counts().index[0]
    for p in PROGS:
        for lab, keys, keep in [
            ("Full", BASE + ["radiation"] + BULK, d.tss != ""),
            (
                "Acquisition",
                BASE + BULK + ["radiation", "mpp", "log_count", "multiple"],
                d.tss != "",
            ),
            (
                "Without largest source",
                BASE + BULK + ["radiation", "mpp", "log_count", "multiple"],
                d.tss != top,
            ),
        ]:
            z = matrix(d, keys + ["c_" + p])[keep].copy()
            z = z.loc[:, z.std() > 1e-6]
            z["time"] = d.loc[keep, ep + "_days"]
            z["event"] = d.loc[keep, ep]
            b = CoxPHFitter().fit(z, "time", "event").summary.loc["c_" + p]
            rows.append(
                dict(
                    endpoint=ep,
                    model=lab,
                    program=p,
                    n=len(z),
                    events=int(z.event.sum()),
                    HR=b["exp(coef)"],
                    lo=b["exp(coef) lower 95%"],
                    hi=b["exp(coef) upper 95%"],
                    p=b["p"],
                )
            )
C = pd.DataFrame(rows)
C["BH"] = C.groupby(["endpoint", "model"]).p.transform(
    lambda v: multipletests(v, method="fdr_bh")[1]
)
C.to_csv(OUT / "programme_survival.csv", index=False)
print("largest source", top)
print(
    C[C.endpoint == "OS"]
    .pivot(index="program", columns="model", values="HR")
    .round(3)
    .join(
        C.query("endpoint=='OS' and model=='Full'")
        .set_index("program")[["lo", "hi", "p", "BH"]]
        .round(3)
    )
    .to_string()
)
m = S[S.source == "slide"].groupby("case").filter(lambda g: len(g) > 1)
rr = []
for p in PROGS:
    v = np.array([g[p].values[:2] for _, g in m.groupby("case")])
    rr.append(dict(program=p, n=len(v), slide_icc=icc(v[:, 0], v[:, 1])))
rr = pd.DataFrame(rr)
rr["rho_with_CD8"] = [
    spearmanr(pt.c_CD8_effector, pt["c_" + p]).statistic for p in PROGS
]
tt = tc.dropna(subset=["Malignant"])
rr["rho_mpp"] = [spearmanr(tt["c_" + p], tt.mpp).statistic for p in PROGS]
F = [tc.groupby("tss")["c_" + p] for p in PROGS]
rr["source_eta2"] = [
    float(
        (g.size() * (g.mean() - tc["c_" + p].mean()) ** 2).sum()
        / ((tc["c_" + p] - tc["c_" + p].mean()) ** 2).sum()
    )
    for g, p in zip(F, PROGS)
]
rr.to_csv(OUT / "slide_reproducibility.csv", index=False)
print(rr.round(3).to_string())
