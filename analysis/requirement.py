"""Post hoc: map fidelity needed for the exclusion index, by simulation on measured sections."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from reliability import *

GRID = [0, 0.1, 0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
NSIM = 12


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def sim(s, seed):
    rng = np.random.default_rng(seed)
    d, xy, tr, pr = load(s)
    lat = lattice(xy)
    A = lat[0]
    ze, zc = zs(tr[:, EP]), zs(tr[:, CD])
    mu, sd = tr[:, CD].mean(), tr[:, CD].std()

    def noise(z):
        n = rng.standard_normal(len(z))
        n = n + A @ n
        n = zs(n + A @ n)
        return zs(n - z * (n * z).mean())

    i0, r0 = region(xy, tr[:, EP], lat)
    t = contrast(tr[:, CD], i0, r0)
    rows = []
    for k in range(NSIM):
        ne, nc = noise(ze), noise(zc)
        regs = {g: region(xy, g * ze + np.sqrt(1 - g * g) * ne, lat) for g in GRID}
        for h in GRID:
            u = h * zc + np.sqrt(1 - h * h) * nc
            for mode, f in [("matched", 1.0), ("shrunken", h)]:
                y = (mu + sd * f * u).clip(0)
                rows += [
                    dict(
                        section=s,
                        donor=d,
                        sim=k,
                        r_ep=g,
                        r_cd=h,
                        mode=mode,
                        truth=t,
                        est=contrast(y, *regs[g]),
                    )
                    for g in GRID
                ]
    return rows


if __name__ == "__main__":
    R0 = Parallel(n_jobs=6)(delayed(sim)(s, 500 + i) for i, s in enumerate(VIS.index))
    D = pd.DataFrame([x for r in R0 for x in r])
    g = (
        D.groupby(["mode", "r_ep", "r_cd", "sim", "donor"])[["truth", "est"]]
        .mean()
        .reset_index()
    )
    rec = [
        dict(
            zip(["mode", "r_ep", "r_cd", "sim"], k),
            icc=icc(b.truth.values, b.est.values),
            rho=spearmanr(b.truth, b.est).statistic,
            slope=np.polyfit(b.truth, b.est, 1)[0],
        )
        for k, b in g.groupby(["mode", "r_ep", "r_cd", "sim"])
    ]
    q = (
        pd.DataFrame(rec)
        .groupby(["mode", "r_ep", "r_cd"])[["icc", "rho", "slope"]]
        .agg(["mean", "std"])
    )
    q.columns = ["_".join(c) for c in q.columns]
    q.reset_index().to_csv(OUT / "fidelity_requirement.csv", index=False)
    for m in ["matched", "shrunken"]:
        print(m)
        print(q.loc[m].icc_mean.unstack("r_cd").round(2).to_string())
