"""Post hoc sensitivity to TCGA tissue source site and the amount of analyzable tissue.
TSS is a collection-site code. It cannot identify the scanner.
"""

from outcomes import BASE, BULK, eligible, matrix, CoxPHFitter, pd, np, R, multipletests


def run():
    tc = pd.read_csv(R / "tcga_linked.csv")
    slide = pd.read_csv(R / "slide_geometry.csv.gz").query(
        "cohort=='TCGA' and model=='context' and width==100 and q==.5"
    )
    counts = slide.groupby("case").agg(
        all_sites=("kept", "sum"), n_slides=("slide", "size")
    )
    tc = tc.join(counts, on="case", validate="1:1")
    tc["log_count"] = np.log(tc.all_sites)
    tc["multiple"] = (tc.n_slides > 1).astype(int)
    tc["tss"] = tc.case.str.split("-").str[1]
    largest = tc.tss.value_counts().index[0]
    specs = [
        ("Acquisition", "none"),
        ("Within TSS", "strata"),
        ("TSS robust", "cluster"),
        ("Omit largest TSS", "drop"),
    ]
    records = []
    for ep in ["OS", "PFI"]:
        base = eligible(tc, ep, True)
        for name, kind in specs:
            d = (
                base[base.tss != largest].reset_index(drop=True)
                if kind == "drop"
                else base.copy()
            )
            z = matrix(
                d, BASE + BULK + ["radiation", "mpp", "log_count", "multiple", "IEI"]
            )
            z["time"] = d[ep + "_days"]
            z["event"] = d[ep]
            args = {}
            if kind in ("strata", "cluster"):
                z["source"] = d.tss
                args = (
                    {"strata": ["source"]}
                    if kind == "strata"
                    else {"cluster_col": "source", "robust": True}
                )
            m = CoxPHFitter().fit(z, "time", "event", **args)
            b = m.summary.loc["IEI"]
            records.append(
                dict(
                    endpoint=ep,
                    model=name,
                    n=len(d),
                    events=int(d[ep].sum()),
                    sites=d.tss.nunique(),
                    omitted=largest if kind == "drop" else "",
                    HR=b["exp(coef)"],
                    lo=b["exp(coef) lower 95%"],
                    hi=b["exp(coef) upper 95%"],
                    p=b.p,
                )
            )
    a = pd.DataFrame(records)
    a["BH"] = multipletests(a.p, method="fdr_bh")[1]
    a.to_csv(R / "acquisition_sensitivity.csv", index=False)
    print(a.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
