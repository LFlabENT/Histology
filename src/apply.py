"""Frozen model application. Subsampled bags are for the clinical MIL comparator only."""

from fit import *
from geometry import geometry, lattice, GEOM
import traceback

A = P / "maps"
A.mkdir(exist_ok=True)


def load(mode, dev):
    state = torch.load(C / (mode + "_ALL.pt"), weights_only=True, map_location=dev)
    m = Graph(state["dim"], state["nv"], state["na"]).to(dev)
    m.load_state_dict(state["state"])
    m.eval()
    return m, state["mu"][:K], state["std"][:K]


@torch.no_grad()
def apply(x, xy, weights, dev):
    m, mu, sd = weights
    q = torch.tensor(context(x, xy), device=dev)
    y = []
    for a in range(0, len(q), 4096):
        h = m.net(q[a : a + 4096])
        pred = nn.functional.linear(h, m.va.weight[:K], m.va.bias[:K])
        y.append((pred * sd + mu).clamp(min=0).cpu().numpy())
    return np.vstack(y)


def one(f, models, dev):
    o = A / f.name
    if o.exists():
        return
    z = np.load(f)
    xy = z["xy"]
    key = "external" if f.name.startswith("C3") else "slide"
    d = json.loads((D / "raw" / key / (f.stem + ".json")).read_text())
    lat = lattice(xy)
    rows = []
    rng = np.random.default_rng(1303)
    # Fixed 256-instance random bag, with replacement only for very small sections.
    view = rng.choice(len(xy), 256, replace=len(xy) < 256)
    output = {"xy": xy, "bag": z["norm"][view], "case": d["case"], "source": key}
    for mode, weights in models.items():
        keyx = "raw" if mode == "raw" else "norm"
        y = apply(z[keyx], xy, weights, dev)
        output[mode] = y
        for row in geometry(xy, y, lat=lat):
            rows.append(
                dict(
                    case=d["case"],
                    slide=f.stem,
                    cohort="TCGA" if key == "slide" else "CPTAC",
                    model=mode,
                    mpp=d["mpp"],
                    **row,
                    **json.loads(str(z["qc"])),
                )
            )
    assert len(rows) > 0
    output["metrics"] = json.dumps(rows)
    with o.with_suffix(".tmp").open("wb") as h:
        np.savez(h, **output)
    o.with_suffix(".tmp").replace(o)
    print(time.strftime("%T"), "OK", f.stem, len(xy), len(rows), flush=True)


def collect():
    frames = []
    for p in sorted(A.glob("*.npz")):
        with np.load(p) as a:
            frames.extend(json.loads(str(a["metrics"])))
    d = pd.DataFrame(frames)
    d.to_csv(R / "slide_geometry.csv.gz", index=False)
    sel = d[(d.model == "context") & (d.q == 0.5) & (d.width == 100)]
    print(
        sel.groupby("cohort").agg(
            {
                "case": "nunique",
                "slide": "count",
                "tissue": "sum",
                "ink": "sum",
                "flat": "sum",
                "kept": "sum",
            }
        ),
        flush=True,
    )
    d.groupby(["cohort", "case", "model", "q", "width"], as_index=False)[
        GEOM + ["mean_cd8", "mean_CAF", "epithelial_mean", "sites", "mpp"]
    ].mean().to_csv(R / "patient_geometry.csv.gz", index=False)


if __name__ == "__main__":
    if "--collect" in sys.argv:
        collect()
        sys.exit()
    dev = lock_gpu(0.12)
    models = {m: load(m, dev) for m in ["context", "raw", "joint"]}
    bad = set()
    while True:
        for f in sorted(E.glob("*.npz")):
            if f.stem.startswith("GSM") or f in bad:
                continue
            try:
                one(f, models, dev)
            except Exception:
                bad.add(f)
                print("FAIL", f, flush=True)
                traceback.print_exc()
        if "--watch" not in sys.argv or Path("logs/stop_maps").exists():
            break
        time.sleep(20)
    collect()
