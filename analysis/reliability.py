"""Post hoc: reliability of the measured reference (UMI count splitting) and
interface agreement for every programme. Uses saved out-of-fold predictions only."""

import sys, json, numpy as np, pandas as pd, scipy.sparse as sp
from pathlib import Path
from paths import ROOT, N
import os

os.chdir(ROOT)
from geometry import lattice, icc, geometry, EP, CD, PROGS
from programs import PROGRAMS
from scipy.stats import spearmanr
from joblib import Parallel, delayed

OUT = N
OUT.mkdir(parents=True, exist_ok=True)
META = pd.read_csv("data/metadata/sections.csv").set_index("section")
VIS = META[META.platform == "Visium"]
NREP = 25


def region(xy, ep, lat, q=0.5, width=100):
    A, i, j, step = lat
    t = 0.5 * ep + 0.5 * (A @ ep)
    inside = t >= np.quantile(t, q)
    cross = inside[i] != inside[j]
    from scipy.spatial import cKDTree

    mid = (xy[i[cross]] + xy[j[cross]]) / 2
    d = cKDTree(mid).query(xy)[0]
    return inside, (~inside) & (d <= width + 3)


def contrast(v, inside, ring):
    c = np.expm1(np.asarray(v, float).clip(0, 10))
    return np.log2((c[ring].mean(0) + 0.01) / (c[inside].mean(0) + 0.01))


def pear(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-12)


def load(s):
    d = VIS.loc[s].donor
    z = np.load(f"data/processed/oof/context/{d}/{s}.npz")
    return d, z["xy"].astype(float), z["truth"].astype(float), z["pred"].astype(float)


def prog(m, idx, lib):
    x = m[:, np.concatenate(idx)].toarray().astype(float)
    x = np.log1p(x / np.maximum(lib, 1)[:, None] * 1e4)
    out, k = [], 0
    for ix in idx:
        out.append(x[:, k : k + len(ix)].mean(1))
        k += len(ix)
    return np.column_stack(out)


def one(s, seed):
    rng = np.random.default_rng(seed)
    d, xy, tr, pr = load(s)
    lat = lattice(xy)
    m = sp.load_npz(f"data/processed/spatial/{s}_counts.npz").tocsr()
    genes = {
        g: i
        for i, g in enumerate(np.load(f"data/processed/spatial/{s}_loc.npz")["genes"])
    }
    idx = [[genes[g] for g in gs if g in genes] for gs in PROGRAMS.values()]
    full = prog(m, idx, np.asarray(m.sum(1)).ravel())
    check = np.abs(full - tr).max()
    ins, ring = region(xy, tr[:, EP], lat)
    ip, rp = region(xy, pr[:, EP], lat)
    rows = [
        dict(
            section=s,
            donor=d,
            program=p,
            r=r,
            truth=a,
            pred=b,
            pred_true_boundary=c,
            true_pred_boundary=e,
            sd_truth=st,
            sd_pred=sq,
            mean_umi=u,
            check=check,
        )
        for p, r, a, b, c, e, st, sq, u in zip(
            PROGS,
            pear(tr, pr),
            contrast(tr, ins, ring),
            contrast(pr, ip, rp),
            contrast(pr, ins, ring),
            contrast(tr, ip, rp),
            tr.std(0),
            pr.std(0),
            [np.asarray(m[:, ix].sum(1)).mean() for ix in idx],
        )
    ]
    rel = []
    dat = np.rint(m.data).astype(np.int64)
    for k in range(NREP):
        h = rng.binomial(dat, 0.5)
        a = m.copy()
        a.data = h.astype("f")
        b = m.copy()
        b.data = (dat - h).astype("f")
        A = prog(a, idx, np.asarray(a.sum(1)).ravel())
        B = prog(b, idx, np.asarray(b.sum(1)).ravel())
        rr = pear(A, B)
        ia, ra = region(xy, A[:, EP], lat)
        ib, rb = region(xy, B[:, EP], lat)
        dice = 2 * (ia & ib).sum() / (ia.sum() + ib.sum())
        ca, cb = contrast(A, ia, ra), contrast(
            B, ib, rb
        )  # boundary and signal both re-measured
        fa, fb = contrast(A, ins, ring), contrast(
            B, ins, ring
        )  # full-depth boundary held fixed
        rel += [
            dict(
                section=s,
                donor=d,
                rep=k,
                program=p,
                r_half=x,
                dice=dice,
                a=u,
                b=v,
                fa=f,
                fb=g,
            )
            for p, x, u, v, f, g in zip(PROGS, rr, ca, cb, fa, fb)
        ]
    print(s, round(check, 5), flush=True)
    return rows, rel


if __name__ == "__main__":
    res = Parallel(n_jobs=6)(delayed(one)(s, 1000 + i) for i, s in enumerate(VIS.index))
    A = pd.DataFrame([x for r in res for x in r[0]])
    B = pd.DataFrame([x for r in res for x in r[1]])
    A.to_csv(OUT / "programme_contrast_sections.csv", index=False)
    B.to_csv(OUT / "count_split_sections.csv.gz", index=False)
    rng = np.random.default_rng(77)
    out = []
    for p in PROGS:
        a = (
            A[A.program == p]
            .groupby("donor")[
                ["r", "truth", "pred", "pred_true_boundary", "true_pred_boundary"]
            ]
            .mean()
        )
        b = B[B.program == p]
        rh = b.groupby(["donor", "section"]).r_half.mean().groupby("donor").mean()
        rel = 2 * rh / (1 + rh)

        def splits(u, v):
            t = []
            for _, g in b.groupby("rep"):
                q = g.groupby("donor")[[u, v]].mean()
                t.append(icc(q[u].values, q[v].values))
            h = np.mean(t)
            return h, 2 * h / (1 + h)

        x, y = a.truth.values, a.pred.values
        bs = np.array(
            [
                [icc(x[i], y[i]), np.median(a.r.values[i])]
                for i in rng.integers(0, 12, (2000, 12))
            ]
        )
        h1, f1 = splits("a", "b")
        h2, f2 = splits("fa", "fb")
        lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        out.append(
            dict(
                program=p,
                r=np.median(a.r),
                r_lo=lo[1],
                r_hi=hi[1],
                half_r=np.median(rh),
                reliability=np.median(rel),
                ceiling_r=np.median(np.sqrt(rel.clip(0))),
                icc=icc(x, y),
                icc_lo=lo[0],
                icc_hi=hi[0],
                rho=spearmanr(x, y).statistic,
                split_icc=h1,
                split_icc_full=f1,
                split_icc_fixed=h2,
                split_icc_fixed_full=f2,
                sd_truth=x.std(ddof=1),
                sd_pred=y.std(ddof=1),
                mean_truth=x.mean(),
                mean_pred=y.mean(),
                icc_true_boundary=icc(x, a.pred_true_boundary.values),
                icc_true_signal=icc(x, a.true_pred_boundary.values),
            )
        )
    out = pd.DataFrame(out)
    out.to_csv(OUT / "programme_reliability.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(out.round(3).to_string())
    print(
        "mask dice between halves",
        B[B.program == "Epithelium"].groupby("donor").dice.mean().median(),
    )
