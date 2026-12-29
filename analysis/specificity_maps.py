"""Post hoc: outer-band contrast for all 13 programmes on every clinical slide (specificity control)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from reliability import *
import glob


def slide(p):
    with np.load(p) as z:
        xy = z["xy"].astype(float)
        v = z["context"].astype(float)
        case = str(z["case"])
        src = str(z["source"])
    lat = lattice(xy)
    i, r = region(xy, v[:, EP], lat)
    c = contrast(v, i, r)
    return dict(
        slide=Path(p).stem,
        case=case,
        source=src,
        sites=len(xy),
        **dict(zip(PROGS, c)),
        **{"mean_" + k: m for k, m in zip(PROGS, v.mean(0))},
    )


if __name__ == "__main__":
    f = sorted(glob.glob("data/processed/maps/*.npz"))
    D = pd.DataFrame(Parallel(n_jobs=8)(delayed(slide)(p) for p in f))
    D.to_csv(OUT / "slide_programme_contrast.csv", index=False)
    pt = D.groupby("case")[PROGS].mean()
    for c in ["tcga", "cptac"]:
        l = pd.read_csv(f"results/tables/{c}_linked.csv").set_index("case")
        j = l.join(pt, rsuffix="_c")
        print(
            c,
            len(j),
            "max |IEI - recomputed|",
            (j.IEI - j["CD8_effector"]).abs().max(),
            D.source.unique(),
        )
