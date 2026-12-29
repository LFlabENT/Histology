"""Post hoc: does the grid-scale index track where CD8 T cells lie? Cell-level Xenium, no images or predictions needed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from reliability import *
import glob, gzip, h5py
from scipy.spatial import cKDTree

LIN = dict(
    Epithelial="EPCAM COL17A1 SERPINB3 LY6D EHF CLCA2 SOX2 KRT7 GPRC5A",
    Fibroblast="COL5A2 PDGFRA PDGFRB ACTA2 ASPN FBN1 FBLN1 SFRP2 SFRP4 THBS2 VCAN THY1 MFAP5 OGN DPT",
    Endothelial="PECAM1 VWF RAMP2 EGFL7 CLEC14A ERG SOX17 SOX18",
    Myeloid="CD68 CD163 CD14 AIF1 FCGR3A MS4A6A MRC1 SPI1 MPEG1",
    T_NK="CD2 CD3D CD3E TRAC CD247 CD7 TRBC1 TRBC2 CD8A GZMK GNLY NKG7 KLRD1",
    B_plasma="MS4A1 CD79A MZB1 DERL3 TNFRSF17 BANK1",
)
SPEC = META[META.platform == "Xenium"]


def run(s):
    f = glob.glob(f"data/raw/geo/xenium/{s}*_cell_feature_matrix.h5")[0]
    with h5py.File(f) as h:
        d = h["matrix"]
        m = sp.csc_matrix(
            (d["data"][:].astype("f"), d["indices"][:], d["indptr"][:]),
            shape=d["shape"][:],
        ).T.tocsr()
        g = d["features/name"].asstr()[:]
        b = d["barcodes"].asstr()[:]
    c = pd.read_parquet(
        gzip.open(glob.glob(f"data/raw/geo/xenium/{s}*_cells.parquet.gz")[0]),
        columns=["cell_id", "x_centroid", "y_centroid"],
    )
    c.index = [x.decode() if isinstance(x, bytes) else x for x in c.cell_id]
    xy = c.loc[b, ["x_centroid", "y_centroid"]].to_numpy(float)
    ix = {k: i for i, k in enumerate(g)}
    S = np.column_stack(
        [
            np.asarray(m[:, [ix[k] for k in v.split() if k in ix]].sum(1)).ravel()
            for v in LIN.values()
        ]
    )
    lin = np.where(S.max(1) >= 2, S.argmax(1), -1)
    ok = lin >= 0
    xy, lin = xy[ok], lin[ok]
    cd8 = (np.asarray(m[:, ix["CD8A"]].todense()).ravel()[ok] >= 1) & (lin == 4)
    nn = cKDTree(xy).query(xy, k=21)[1][:, 1:]
    nest = (lin[nn] == 0).mean(1) >= 0.5
    dist = cKDTree(xy[nest]).query(xy)[0]
    rec = dict(
        section=s,
        donor=SPEC.loc[s].donor,
        cells=len(xy),
        cd8=int(cd8.sum()),
        epithelial=float((lin == 0).mean()),
        nest=float(nest.mean()),
    )
    for w in (50, 100, 200):
        band = (~nest) & (dist <= w)
        a, z = cd8[band].mean(), cd8[nest].mean()
        rec[f"cell_{w}"] = np.log2((a + 0.001) / (z + 0.001))
        rec[f"band_{w}"] = a
    rec["nest_cd8"] = z
    L = np.load(f"data/processed/spatial/{s}_loc.npz")["xy"].astype(float)
    T = np.load(f"data/processed/targets/{s}.npz")["programs"].astype(float)
    lat = lattice(L)
    i, r = region(L, T[:, EP], lat)
    rec["grid"] = contrast(T[:, CD], i, r)
    # grid boundary quality against the cell-derived nests
    share = np.array(
        [
            nest[k].mean() if len(k) else np.nan
            for k in cKDTree(xy).query_ball_point(L, 50)
        ]
    )
    rec["boundary_auc"] = float(
        (lambda y, x: (pd.Series(x).rank()[y].mean() - (y.sum() + 1) / 2) / (~y).sum())(
            share >= 0.5, 0.5 * T[:, EP] + 0.5 * (lat[0] @ T[:, EP])
        )
    )
    p = Path(f"data/processed/oof/joint/{rec['donor']}/{s}.npz")
    if p.exists():
        z = np.load(p)
        lt = lattice(z["xy"].astype(float))
        i, r = region(z["xy"].astype(float), z["pred"][:, EP].astype(float), lt)
        rec["pred"] = contrast(z["pred"][:, CD], i, r)
    ex = None
    if s == "GSM9054482":
        ex = dict(xy=xy.astype("f"), lin=lin, cd8=cd8, nest=nest, dist=dist.astype("f"))
    return rec, ex


if __name__ == "__main__":
    o = Parallel(n_jobs=5)(delayed(run)(s) for s in SPEC.index)
    D = pd.DataFrame([a for a, _ in o])
    D.to_csv(OUT / "xenium_cell_exclusion.csv", index=False)
    for a, e in o:
        if e is not None:
            np.savez_compressed(
                OUT / "xenium_example_cells.npz", section=a["section"], **e
            )
    print(D.round(3).to_string())
    B = D.groupby("donor").mean(numeric_only=True)
    rng = np.random.default_rng(3)
    for n, Q in [("specimen", D), ("donor", B)]:
        for c in ["cell_50", "cell_100", "cell_200"]:
            print(
                n,
                c,
                len(Q),
                "rho",
                round(spearmanr(Q.grid, Q[c]).statistic, 3),
                "r",
                round(np.corrcoef(Q.grid, Q[c])[0, 1], 3),
            )
        q = Q.dropna(subset=["pred"])
        print(
            n,
            "pred vs cell_100",
            len(q),
            round(spearmanr(q.pred, q.cell_100).statistic, 3),
            "pred vs grid",
            round(spearmanr(q.pred, q.grid).statistic, 3),
        )
    x, y = B.grid.values, B.cell_100.values
    print(
        "boot rho",
        np.nanpercentile(
            [
                spearmanr(x[i], y[i]).statistic
                for i in rng.integers(0, len(x), (2000, len(x)))
            ],
            [2.5, 97.5],
        ).round(3),
    )
