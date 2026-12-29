"""Patient-level frozen clinical endpoints and orthogonal transcript-based abundance.
Bulk NNLS fits use no image, outcome or cohort-wide target information.
"""

from programs import *
from pathlib import Path
import pandas as pd, numpy as np, json, gzip, collections, re, sys, os, time
from scipy.optimize import nnls

D = Path("data")
M = D / "metadata"
R = D / "raw"
C = R / "clinical"
T = Path("results/tables")


def stage(x):
    if not isinstance(x, str):
        return np.nan
    for num, level in [("IV", 4), ("III", 3), ("II", 2), ("I", 1)]:
        if x.upper().replace("STAGE", "").strip().startswith(num):
            return level
    return np.nan


def site(x):
    s = x.lower()
    if "larynx" in s and "pharynx" not in s:
        return "Larynx"
    if any(
        t in s for t in ["tonsil", "base of tongue", "oropharyn", "base of the tongue"]
    ):
        return "Oropharynx"
    if any(
        t in s
        for t in [
            "mouth",
            "gum",
            "tongue",
            "buccal",
            "palate",
            "lip, nos",
            "alveol",
            "cheek",
        ]
    ):
        return "Oral"
    return "Other"


def case_tables():
    a = pd.read_csv(C / "survival.tsv", sep="\t", low_memory=False)
    a = a[a["cancer type abbreviation"] == "HNSC"]
    assert (
        a.groupby("_PATIENT")[["OS", "OS.time", "PFI", "PFI.time"]].nunique().max() <= 1
    ).all()
    a = a.drop_duplicates("_PATIENT").set_index("_PATIENT")
    b = pd.DataFrame(json.load(open(C / "cbio_patient.json"))).pivot(
        index="patientId", columns="clinicalAttributeId", values="value"
    )
    c = json.load(open(C / "tcga_cases.json"))["data"]["hits"]
    rows = []
    for t in c:
        who = t["submitter_id"]
        if who not in a.index:
            continue
        x = a.loc[who]
        sx = t.get("exposures", [{}])[0].get("tobacco_smoking_status")
        sm = {"Current Smoker": "Current", "Lifelong Non-Smoker": "Never"}.get(
            sx, "Former" if "Reformed" in str(sx) else "Unknown"
        )
        hpv = b.SUBTYPE.get(who)
        hpv = {"HNSC_HPV-": "Negative", "HNSC_HPV+": "Positive"}.get(hpv, "Unknown")
        rt = b.RADIATION_THERAPY.get(who)
        rt = rt if rt in ["Yes", "No"] else "Unknown"
        ajs = stage(x.ajcc_pathologic_tumor_stage)
        if np.isnan(ajs):
            ajs = stage(x.clinical_stage)
        rows.append(
            dict(
                case=who,
                age=x.age_at_initial_pathologic_diagnosis,
                male=int(str(x.gender).upper() == "MALE"),
                smoking=sm,
                stage=ajs,
                hpv=hpv,
                radiation=rt,
                site=site(t["primary_site"]),
                raw_site=t["primary_site"],
                OS=x.OS,
                OS_days=x["OS.time"],
                PFI=x.PFI,
                PFI_days=x["PFI.time"],
            )
        )
    o = pd.DataFrame(rows)
    o.to_csv(T / "tcga_clinical.csv", index=False)
    print(
        "TCGA",
        o.shape,
        o.hpv.value_counts().to_dict(),
        o.male.sum(),
        o.age.isna().sum(),
        o.stage.isna().sum(),
    )
    rows = []
    for x in json.load(open(C / "cptac_cases.json"))["data"]["hits"]:
        d = x["demographic"]
        k = x["diagnoses"][0]
        event = {"Dead": 1, "Alive": 0}.get(d["vital_status"], np.nan)
        days = (
            (d.get("days_to_death") if event == 1 else k.get("days_to_last_follow_up"))
            if np.isfinite(event)
            else np.nan
        )
        rows.append(
            dict(
                case=x["submitter_id"],
                age=(k.get("age_at_diagnosis") or np.nan) / 365.25,
                male=int(d.get("sex_at_birth") == "male"),
                stage=stage(k.get("ajcc_pathologic_stage")),
                site=site(k["tissue_or_organ_of_origin"]),
                OS=event,
                OS_days=days,
            )
        )
    ext = pd.DataFrame(rows)
    ext.to_csv(T / "cptac_clinical.csv", index=False)
    print(
        "CPTAC", ext.shape, ext.OS.sum(), (ext.OS_days > 0).sum(), ext.age.isna().sum()
    )


def reference():
    ref = M / "puram_signatures.csv"
    if ref.exists():
        return pd.read_csv(ref, index_col=0)
    with gzip.open(R / "geo/GSE103322_HNSCC_all_data.txt.gz", "rt") as f:
        cells = next(f).strip().split("\t")
        rows = [np.array(next(f).rstrip().split("\t")[1:]) for i in range(5)]
        typ = rows[-1].copy().astype("<U30")
        typ[(rows[2] == "1")] = "Malignant"
        typ[typ == "-Fibroblast"] = "Fibroblast"
        cls = [
            "Malignant",
            "T cell",
            "B cell",
            "Fibroblast",
            "Macrophage",
            "Endothelial",
            "Mast",
            "Dendritic",
        ]
        select = np.column_stack(
            [((typ == c) & (rows[1] == "0")).astype(float) for c in cls]
        )
        print("Puram primary cells", dict(zip(cls, select.sum(0))), flush=True)
        pd.DataFrame({"type": cls, "cells": select.sum(0).astype(int)}).to_csv(
            T / "puram_composition.csv", index=False
        )
        select /= select.sum(0, keepdims=True).clip(1)
        raw = {}
        for line in f:
            gene, val = line.split("\t", 1)
            v = np.fromstring(val, sep="\t")
            if len(v) != len(typ):
                continue
            raw[gene.strip("'")] = np.expm1(np.log(2) * np.minimum(v, 18)) @ select
    z = pd.DataFrame.from_dict(raw, orient="index", columns=cls)
    z = z[~z.index.duplicated()]
    z = z / z.sum(0) * 1e6
    z.to_csv(ref)
    return z


def deconvolve():
    ref = reference()
    metadata = json.load(open(M / "bulk.json"))["data"]["hits"]
    rows = []
    assert len(metadata) == 520
    keep = ~ref.index.str.match("^MT-|^RPL|^RPS|^MALAT1$")
    z = ref.loc[keep & (ref.max(1) > 30)].copy()
    markers = set()
    for name in z.columns:
        other = z.drop(columns=name).mean(1)
        strength = np.log2((z[name] + 10) / (other + 10))
        markers.update(strength.nlargest(35).index)
    genes = sorted(markers)
    subset = sorted(
        markers
        | set(PROGRAMS["CD8_effector"])
        | set(PROGRAMS["T_cell"])
        | {"CD8A", "CD8B"}
    )
    z = z.loc[genes]
    scale = z.max(1).clip(lower=30)
    z.to_csv(T / "puram_marker_matrix.csv")
    mat = (z.div(scale, axis=0)).values
    bac = Path("data/processed/bulk")
    bac.mkdir(exist_ok=True)
    for a in metadata:
        file = R / "tcga" / (a["id"] + ".tsv")
        case = a["cases"][0]["submitter_id"]
        if not file.exists():
            continue
        q = bac / (case + ".csv")
        if not q.is_file():
            b = pd.read_csv(
                file,
                sep="\t",
                skiprows=1,
                usecols=["gene_name", "tpm_unstranded"],
                low_memory=False,
            )
            b = b[b.gene_name.isin(subset)].groupby("gene_name").tpm_unstranded.sum()
            b.to_csv(q)
        else:
            b = pd.read_csv(q, index_col=0).iloc[:, 0]
        y = b.reindex(genes).fillna(0)
        coef, err = nnls(mat, (y / scale).values)
        coef = coef / max(1.0e-8, coef.sum())
        frac = {name.replace(" ", "_"): k for name, k in zip(z.columns, coef)}
        score = lambda keys: np.log2(1 + b.reindex(keys).fillna(0)).mean()
        rows.append(
            dict(
                case=case,
                bulk_cd8=score(PROGRAMS["CD8_effector"]),
                bulk_t=score(PROGRAMS["T_cell"]),
                CD8A=score(["CD8A"]),
                CD8B=score(["CD8B"]),
                markers=int(b.index.isin(genes).sum()),
                residual=err,
                **frac,
            )
        )
    data = pd.DataFrame(rows)
    data.to_csv(T / "bulk_nnls.csv", index=False)
    print(
        "Bulk RNA",
        data.shape,
        data.markers.median(),
        "of",
        len(genes),
        data.T_cell.describe().to_dict(),
        flush=True,
    )


if __name__ == "__main__":
    case_tables()
    deconvolve()
