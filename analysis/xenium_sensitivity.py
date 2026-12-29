"""Sensitivity: cell-level index with depth-normalised, gene-scaled lineage scores instead of raw-count majority."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from xenium_cells import *


def alt(s):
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
    xy = c.loc[b].iloc[:, 1:].to_numpy(float)
    ix = {k: i for i, k in enumerate(g)}
    n = np.asarray(m.sum(1)).ravel()
    ok = n >= 10
    m, xy, n = m[ok], xy[ok], n[ok]
    S = []
    for v in LIN.values():
        x = np.log1p(
            m[:, [ix[k] for k in v.split() if k in ix]].toarray() / n[:, None] * 100
        )
        S.append((x / (x.std(0) + 1e-6)).mean(1))
    S = np.column_stack(S)
    lin = np.where(S.max(1) > 0, S.argmax(1), -1)
    cd8 = (np.asarray(m[:, ix["CD8A"]].todense()).ravel() >= 1) & (lin == 4)
    nest = (lin[cKDTree(xy).query(xy, k=21)[1][:, 1:]] == 0).mean(1) >= 0.5
    dist = cKDTree(xy[nest]).query(xy)[0]
    band = (~nest) & (dist <= 100)
    return dict(
        section=s,
        donor=SPEC.loc[s].donor,
        cells=len(xy),
        nest_alt=nest.mean(),
        epi_alt=(lin == 0).mean(),
        cell_alt=np.log2((cd8[band].mean() + 0.001) / (cd8[nest].mean() + 0.001)),
    )


if __name__ == "__main__":
    D = pd.DataFrame(Parallel(n_jobs=5)(delayed(alt)(s) for s in SPEC.index)).merge(
        pd.read_csv(OUT / "xenium_cell_exclusion.csv")[
            ["section", "grid", "cell_100", "pred"]
        ],
        on="section",
    )
    D.to_csv(OUT / "xenium_cell_sensitivity.csv", index=False)
    print(D.round(2).to_string())
    B = D.groupby("donor").mean(numeric_only=True)
    print(
        "specimen rho",
        spearmanr(D.grid, D.cell_alt).statistic.round(3),
        "donor rho",
        spearmanr(B.grid, B.cell_alt).statistic.round(3),
        "two cell definitions",
        spearmanr(B.cell_100, B.cell_alt).statistic.round(3),
    )
