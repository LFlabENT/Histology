"""Boundary metrics on a physical point graph. Neither outcomes nor bulk RNA
are used to segment or choose the band. The epithelial region is a proxy."""

from programs import *
from pathlib import Path
import pandas as pd, numpy as np, scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import json, sys, time

PROGS = list(PROGRAMS)
EP = PROGS.index("Epithelium")
CD = PROGS.index("CD8_effector")
CAF = PROGS.index("myCAF")
GEOM = ["IEI", "sharpness", "barrier", "dimension", "perimeter_area"]
F = Path("data/processed/oof")
R = Path("results/tables")


def lattice(xy):
    tree = cKDTree(xy)
    ds, idx = tree.query(xy, k=2)
    step = float(np.median(ds[:, 1]))
    assert 80 < step < 120, step
    e = tree.query_pairs(step * 1.12, output_type="ndarray")
    i, j = e.T
    A = sp.csr_matrix(
        (np.ones(2 * len(e)), (np.r_[i, j], np.r_[j, i])), shape=(len(xy), len(xy))
    )
    A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    return A, i, j, step


def dimensions(mid):
    if len(mid) < 15:
        return np.nan
    sizes = np.array([200, 400, 800, 1600])
    bins = []
    for w in sizes:
        a = np.floor((mid - mid.min(0)) / w).astype("i8")
        bins.append(len(np.unique(a[:, 0] * 100000 + a[:, 1])))
    return np.polyfit(np.log(1 / sizes), np.log(bins), 1)[0]


def geometry(
    xy,
    y,
    hexgrid=False,
    qs=(0.4, 0.5, 0.6),
    bands=(50, 100, 200),
    lat=None,
    return_map=False,
):
    y = np.asarray(y, "d")
    xy = xy.astype(float)
    A, i, j, step = lat if lat is not None else lattice(xy)
    tumor = 0.5 * y[:, EP] + 0.5 * (A @ y[:, EP])
    # Defined on the linearized positive program scale with one common pseudocount.
    cd = np.expm1(y[:, CD].clip(0, 10))
    caf = y[:, CAF]
    out = []
    maps = {}
    for q in qs:
        inside = tumor >= np.quantile(tumor, q)
        if inside.mean() < 0.02 or inside.mean() > 0.98:
            continue
        cross = inside[i] != inside[j]
        ii = i[cross]
        jj = j[cross]
        mid = (xy[ii] + xy[jj]) / 2
        if len(ii) < 5:
            continue
        # Signed distance to closest observed face midpoint. Missing locations do not create a fake interface.
        dist = cKDTree(mid).query(xy)[0]
        signed = np.where(inside, -dist, dist)
        if return_map:
            maps[q] = (inside, signed)
        shape = dimensions(mid)
        lengths = np.linalg.norm(xy[ii] - xy[jj], axis=1) / (
            np.sqrt(3) if hexgrid else 1
        )
        area = inside.sum() * step**2 * (np.sqrt(3) / 2 if hexgrid else 1)
        pa = lengths.sum() / area * 1000
        for width in bands:
            # The 50 µm band uses half the site spacing + 3 µm for raster rounding.
            ring = (~inside) & (dist <= width + 3)
            deep = inside
            if ring.sum() < 5:
                continue
            if width == 100:
                base = float(cd[deep].mean())
            edge = float(cd[ring].mean())
            core = float(cd[deep].mean())
            z = np.log2((edge + 0.01) / (core + 0.01))
            # Proportion of boundary length adjacent to upper-quartile stromal myCAF signal.
            target = np.where(inside[ii], jj, ii)
            caf_cut = np.quantile(caf, 0.75)
            # Wider bands average across nearby stromal neighbours, keeping the same arc-length weighting.
            filt = caf.copy()
            if width > 50:
                wt = A @ ring.astype("d")
                tot = A @ (ring * caf)
                filt = (caf + tot * width / 100) / (1 + wt * width / 100)
            barrier = np.average(filt[target] > caf_cut, weights=lengths)
            mids = np.array([-1.5, -0.5, 0.5, 1.5]) * width
            means = []
            for b in mids:
                reg = (np.sign(signed) == np.sign(b)) & (
                    np.abs(np.abs(signed) - abs(b)) <= width / 2 + 3
                )
                means.append(cd[reg].mean() if reg.sum() >= 5 else np.nan)
            d = np.abs(np.diff(means)) * 100 / width
            out.append(
                dict(
                    q=q,
                    width=width,
                    IEI=z,
                    sharpness=float(np.nanmax(d)) if np.isfinite(d).any() else np.nan,
                    barrier=barrier,
                    dimension=shape,
                    perimeter_area=pa,
                    mean_cd8=cd.mean(),
                    edge_cd8=edge,
                    core_cd8=core,
                    mean_CAF=caf.mean(),
                    epithelial_mean=y[:, EP].mean(),
                    sites=len(xy),
                    interface_sites=int(ring.sum()),
                    inside_sites=int(inside.sum()),
                    boundary_mm=lengths.sum() / 1000,
                    spacing_um=step,
                )
            )
    return (out, maps) if return_map else out


def icc(x, y):
    # Single-measure absolute agreement, two-way mixed model, ICC(A,1).
    a = np.column_stack([x, y])
    a = a[np.isfinite(a).all(1)]
    n, k = a.shape
    if n < 3:
        return np.nan
    gm = a.mean()
    r = a.mean(1)
    c = a.mean(0)
    msr = k * r.var(ddof=1)
    msc = n * c.var(ddof=1)
    mse = np.square(a - r[:, None] - c + gm).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n + 1e-15)


def spatial():
    info = pd.read_csv("data/metadata/sections.csv").set_index("section")
    data = []
    for path in sorted(F.glob("*/*/GSM*.npz")):
        mode = path.parents[1].name
        fold = path.parent.name
        s = path.stem
        meta = info.loc[s]
        hexgrid = meta.platform == "Visium"
        a = np.load(path)
        xy = a["xy"]
        lat = lattice(xy)
        for src in ["truth", "pred"]:
            metrics = geometry(xy, a[src], hexgrid=hexgrid, lat=lat)
            data.extend(
                dict(
                    model=mode,
                    fold=fold,
                    donor=meta.donor,
                    platform=meta.platform,
                    section=s,
                    source=src,
                    **row,
                )
                for row in metrics
            )
    z = pd.DataFrame(data)
    z.to_csv(R / "section_geometry.csv.gz", index=False)
    clean = z[z.fold == z.donor]
    by = (
        clean.groupby(["model", "platform", "q", "width", "donor", "source"])[GEOM]
        .mean()
        .unstack("source")
    )
    results = []
    rng = np.random.default_rng(430)
    for key, a in by.groupby(level=[0, 1, 2, 3]):
        for name in GEOM:
            q = a[name].dropna()
            x, y = q.truth.values, q.pred.values
            n = len(x)
            if n < 3:
                continue
            d = y - x
            t = icc(x, y)
            lo = hi = np.nan
            if key[2] == 0.5 and key[3] == 100:
                sim = [icc(x[ind], y[ind]) for ind in rng.integers(0, n, (1000, n))]
                lo, hi = np.nanpercentile(sim, [2.5, 97.5])
            results.append(
                dict(zip(["model", "platform", "q", "width"], key))
                | dict(
                    metric=name,
                    n=n,
                    icc=t,
                    lower=lo,
                    upper=hi,
                    bias=d.mean(),
                    loa_low=d.mean() - 1.96 * d.std(ddof=1),
                    loa_high=d.mean() + 1.96 * d.std(ddof=1),
                    spearman=spearmanr(x, y).statistic,
                    mae=abs(d).mean(),
                )
            )
    a = pd.DataFrame(results)
    a.to_csv(R / "geometry_agreement.csv", index=False)
    print(
        a.query("model=='context' and q==0.5 and width==100")[
            ["metric", "n", "icc", "lower", "upper", "spearman"]
        ]
        .round(3)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    spatial()
