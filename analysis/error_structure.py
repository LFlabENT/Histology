"""Post hoc: spatial structure of model error, effect of unstructured error, section-to-section variation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from requirement import *


def moran(v, A):
    v = zs(v)
    return float((v * (A @ v)).mean())


def err(s, seed):
    rng = np.random.default_rng(seed)
    d, xy, tr, pr = load(s)
    lat = lattice(xy)
    A = lat[0]
    out = []
    for nm, c in [("Epithelium", EP), ("CD8_effector", CD)]:
        zt, zp = zs(tr[:, c]), zs(pr[:, c])
        e = zs(zp - zt * (zp * zt).mean())
        n = rng.standard_normal(len(zt))
        n1 = n + A @ n
        n2 = zs(n1 + A @ n1)
        out.append(
            dict(
                section=s,
                donor=d,
                program=nm,
                moran_error=moran(e, A),
                moran_truth=moran(zt, A),
                moran_sim=moran(n2, A),
            )
        )
    i0, r0 = region(xy, tr[:, EP], lat)
    t = contrast(tr[:, CD], i0, r0)
    ze, zc = zs(tr[:, EP]), zs(tr[:, CD])
    mu, sd = tr[:, CD].mean(), tr[:, CD].std()
    w = []
    for k in range(8):
        a = zs(rng.standard_normal(len(ze)))
        b = zs(rng.standard_normal(len(ze)))
        for g in GRID:
            reg = region(xy, g * ze + np.sqrt(1 - g * g) * a, lat)
            w.append(
                dict(
                    donor=d,
                    sim=k,
                    f=g,
                    truth=t,
                    est=contrast(
                        (mu + sd * (g * zc + np.sqrt(1 - g * g) * b)).clip(0), *reg
                    ),
                )
            )
    return out, w


if __name__ == "__main__":
    o = Parallel(n_jobs=4)(delayed(err)(s, 90 + i) for i, s in enumerate(VIS.index))
    E = pd.DataFrame([x for a, _ in o for x in a])
    E.to_csv(OUT / "error_structure.csv", index=False)
    print(
        E.groupby("program")[["moran_error", "moran_truth", "moran_sim"]]
        .median()
        .round(3)
    )
    W = (
        pd.DataFrame([x for _, a in o for x in a])
        .groupby(["f", "sim", "donor"])
        .mean()
        .reset_index()
    )
    U = pd.Series(
        {
            f: np.mean([icc(q.truth.values, q.est.values) for _, q in b.groupby("sim")])
            for f, b in W.groupby("f")
        }
    )
    U.rename("icc").rename_axis("f").to_csv(OUT / "requirement_unstructured.csv")
    print(U.round(2).to_string())
    A = pd.read_csv(OUT / "programme_contrast_sections.csv")
    q = A[A.program == "CD8_effector"]
    k = q.groupby("donor").truth.agg(["mean", "var", "size"])
    msw = (k["var"].fillna(0) * (k["size"] - 1)).sum() / (k["size"] - 1).sum()
    N, a = k["size"].sum(), len(k)
    msb = (k["size"] * (k["mean"] - q.truth.mean()) ** 2).sum() / (a - 1)
    n0 = (N - (k["size"] ** 2).sum() / N) / (a - 1)
    vb = (msb - msw) / n0
    print(
        "section-level: within SD",
        round(msw**0.5, 3),
        "between var",
        round(vb, 3),
        "ICC(1)",
        round(vb / (vb + msw), 3),
    )
    print(q[["section", "donor", "truth", "pred"]].round(2).T.to_string())
