"""Leave one tissue source out of the acquisition-adjusted survival models."""

from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

BASE = ["age", "male", "stage", "site", "smoking", "hpv"]
BULK = ["T_cell", "bulk_cd8"]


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


def analyse(source=Path("results/tables"), out=Path("results/sensitivity")):
    out.mkdir(parents=True, exist_ok=True)
    tc = pd.read_csv(source / "tcga_linked.csv")
    slide = pd.read_csv(source / "slide_geometry.csv.gz").query(
        "cohort=='TCGA' and model=='context' and width==100 and q==.5"
    )
    counts = slide.groupby("case").agg(total=("kept", "sum"), nslides=("slide", "size"))
    tc = tc.join(counts, on="case", validate="1:1")
    tc["log_count"] = np.log(tc.total)
    tc["multiple"] = (tc.nslides > 1).astype(int)
    tc["tss"] = tc.case.str.split("-").str[1]
    estimates = []
    for end in ["OS", "PFI"]:
        d = eligible(tc, end, True)
        X = matrix(
            d, BASE + BULK + ["radiation", "mpp", "log_count", "multiple", "IEI"]
        )
        assert d.tss.nunique() == 26
        for site in ["All", *d.tss.value_counts().index]:
            mask = d.tss != site
            z = X.loc[mask].copy()
            z = z.loc[:, z.std() > 1e-6]
            z["time"] = d.loc[mask, end + "_days"]
            z["event"] = d.loc[mask, end]
            b = CoxPHFitter().fit(z, "time", "event").summary.loc["IEI"]
            estimates.append(
                dict(
                    endpoint=end,
                    omitted=site,
                    n=len(z),
                    events=int(z.event.sum()),
                    removed=int((~mask).sum()),
                    removed_events=int(d.loc[~mask, end].sum()),
                    HR=b["exp(coef)"],
                    lo=b["exp(coef) lower 95%"],
                    hi=b["exp(coef) upper 95%"],
                )
            )
    df = pd.DataFrame(estimates)
    df.to_csv(out / "source_deletion.csv", index=False)
    assert np.allclose(
        df[df.omitted == "All"].HR,
        pd.read_csv(source / "acquisition_sensitivity.csv")
        .query("model=='Acquisition'")
        .HR,
    )


if __name__ == "__main__":
    analyse()
