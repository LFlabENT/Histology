"""Donor-held-out spatial expression prediction. No survival or treatment variables enter this module."""

from device import torch, lock_gpu
from torch import nn
import numpy as np, pandas as pd, json, time, sys, os, hashlib
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from scipy.sparse import csr_matrix, diags
from programs import *

D = Path("data")
P = D / "processed"
M = D / "metadata"
E = P / "features"
T = P / "targets"
R = Path("results/tables")
F = P / "oof"
C = Path("checkpoints")
for d in [R, F, C]:
    d.mkdir(exist_ok=True, parents=True)
K = len(PROGRAMS)
MODELS = ["context", "patch", "mse", "raw", "joint"]


def context(z, xy, local=False):
    z = z.astype("f")
    z = np.clip((z - z.mean(0)) / (z.std(0) + 0.035), -5, 5)
    if local:
        return z
    tree = cKDTree(xy)
    dist, ind = tree.query(xy, k=9, distance_upper_bound=146)
    row, idx = np.where(np.isfinite(dist) & (dist > 0))
    W = csr_matrix(
        (np.exp(-0.5 * (dist[row, idx] / 100) ** 2).astype("f"), (row, ind[row, idx])),
        shape=(len(z), len(z)),
    )
    W = diags(1 / np.maximum(np.asarray(W.sum(1)).ravel(), 0.01)) @ W
    n = W @ z
    return np.concatenate([z, n, W @ n], axis=1)


class Graph(nn.Module):
    def __init__(self, d, nv, na):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )
        self.va = nn.Linear(96, nv)
        self.xp = nn.Linear(96, K)
        self.shared = nn.Linear(96, na)

    def forward(self, x, platform="V"):
        h = self.net(x)
        return self.va(h) if platform == "V" else self.xp(h), self.shared(h)


def loss(p, t, corr=True):
    # Inputs are standardized within-section expression. Constant targets have zero correlation contribution.
    p = p.float()
    t = t.float()
    m = (p - t).square().mean()
    if not corr:
        return m
    p = p - p.mean(0)
    t = t - t.mean(0)
    r = (p * t).mean(0) / (p.square().mean(0) * t.square().mean(0) + 1e-5).sqrt()
    return m - 0.25 * r.mean()


def corr_np(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    d = np.sqrt((x * x).sum(0) * (y * y).sum(0))
    return np.divide((x * y).sum(0), d, out=np.full(d.shape, np.nan), where=d > 1e-6)


def correlations(x, y):
    r = corr_np(x.astype("d"), y.astype("d"))
    rho = []
    for a in range(0, x.shape[1], 96):
        rho.extend(
            corr_np(
                rankdata(x[:, a : a + 96], axis=0), rankdata(y[:, a : a + 96], axis=0)
            )
        )
    return r, rho


def tensors(meta, dev):
    bag = {}
    for a in meta.itertuples():
        with (
            np.load(T / (a.section + ".npz")) as t,
            np.load(E / (a.section + ".npz")) as f,
        ):
            val = np.column_stack([t["programs"], t["values"]]).astype("f")
            d = {
                "platform": a.platform[0],
                "who": a.donor,
                "m": val.mean(0),
                "sd": val.std(0),
                "pc": t["counts"],
                "xy": f["xy"],
            }
            d["y"] = torch.from_numpy(val).to(dev)
            for k in ["norm", "raw"]:
                d[k] = torch.from_numpy(context(f[k], f["xy"])).to(dev)
            bag[a.section] = d
    return bag


def train(bag, fold, mode, dev, hvg, req, anc, union):
    seed = 4092
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    joint = mode == "joint"
    feature = "raw" if mode == "raw" else "norm"
    dim = 384 if mode == "patch" else 1152

    def hold(d):
        return d["who"] == fold or (
            fold.startswith("exclude_") and d["who"].startswith(fold[-1])
        )

    tr = [s for s, d in bag.items() if not hold(d) and (joint or d["platform"] == "V")]
    te = [s for s, d in bag.items() if hold(d) and (joint or d["platform"] == "V")]
    assert not set(bag[s]["who"] for s in te) & set(bag[s]["who"] for s in tr)
    hvgs = hvg.get(fold, hvg["ALL"])
    aset = set(anc)
    others = sorted((set(hvgs) | set(req)) - aset)
    lookup = {g: i + K for i, g in enumerate(union)}
    ids = {
        "V": np.r_[np.arange(K), [lookup[g] for g in others + anc]],
        "X": np.arange(K + len(anc)),
    }
    ref = {}
    store = {}
    pools = {}
    for tag in ["V", "X"] if joint else ["V"]:
        items = [s for s in tr if bag[s]["platform"] == tag]
        ix = ids[tag]
        pools[tag] = items
        mu = np.mean([bag[s]["m"][ix] for s in items], axis=0)
        sd = np.sqrt(np.mean([bag[s]["sd"][ix] ** 2 for s in items], axis=0)).clip(
            0.035
        )
        ref[tag] = (mu, sd)
        for s in items:
            b = bag[s]
            td = (b["y"][:, ix] - torch.tensor(b["m"][ix], device=dev)) / torch.tensor(
                sd, device=dev
            )
            store[s] = td.clamp(-6, 6)
    model = Graph(dim, K + len(others), len(anc)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.02)
    steps = 380 if joint else 280
    for i in range(steps):
        tag = "X" if joint and i % 4 == 3 else "V"
        s = rng.choice(pools[tag])
        b = bag[s]
        idx = torch.randint(0, len(b["xy"]), (384,), device=dev)
        x = b[feature][idx, :dim]
        y = store[s][idx]
        p, a = model(x, tag)
        l = loss(p[:, :K], y[:, :K], mode != "mse") + 0.35 * loss(
            a, y[:, -len(anc) :], mode != "mse"
        )
        if tag == "V":
            l = l + 0.45 * loss(p[:, K:], y[:, K : -len(anc)], mode != "mse")
        if i == int(0.80 * steps):
            for g in opt.param_groups:
                g["lr"] *= 0.25
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        opt.step()
    model.eval()
    outdir = F / mode / fold
    outdir.mkdir(exist_ok=True, parents=True)
    if fold == "ALL" or mode == "context":
        torch.save(
            {
                "state": model.state_dict(),
                "dim": dim,
                "nv": K + len(others),
                "na": len(anc),
                "mu": torch.from_numpy(ref["V"][0]),
                "std": torch.from_numpy(ref["V"][1]),
                "training": tr,
                "fold": fold,
                "mode": mode,
            },
            C / (mode + "_" + fold + ".pt"),
        )
    gene_rows = []
    rows = []
    with torch.no_grad():
        for s in te:
            b = bag[s]
            tag = b["platform"]
            ix = ids[tag]
            mu, sd = ref[tag]
            val = b["y"][:, ix].cpu().numpy()
            p, a = model(b[feature][:, :dim], tag)
            pred = (torch.cat([p, a], 1).cpu().numpy() * sd + mu).clip(min=0)
            assert (np.isfinite(pred)).all()
            gene = others + anc if tag == "V" else anc
            np.savez(
                outdir / (s + ".npz"),
                xy=b["xy"],
                pred=pred[:, :K],
                truth=val[:, :K],
                mu=mu[:K],
            )
            r, rho = correlations(val, pred)
            mse = ((pred - val) ** 2).mean(0)
            base = ((val - mu) ** 2).mean(0)
            frame = pd.DataFrame(
                {
                    "section": s,
                    "donor": b["who"],
                    "platform": tag,
                    "model": mode,
                    "fold": fold,
                    "name": [*PROGRAMS, *gene],
                    "kind": ["program"] * K + ["gene"] * len(gene),
                    "category": ["Program"] * K
                    + [GROUPS.get(g, "Other") for g in gene],
                    "hvg": [False] * K + [g in hvgs for g in gene],
                    "pearson": r,
                    "spearman": rho,
                    "mse": mse,
                    "mse_mean": base,
                    "n_spots": len(pred),
                    "program_size": list(b["pc"]) + [1] * len(gene),
                }
            )
            gene_rows.append(frame)
            rows.append([s, np.nanmedian(r[K:]), np.nanmedian(r[:K])])
    if gene_rows:
        pd.concat(gene_rows).to_csv(
            outdir / "scores.csv.gz", index=False, float_format="%.7g"
        )
    (outdir / "design.json").write_text(
        json.dumps(
            dict(
                train=tr,
                test=te,
                hvg=hvgs,
                parameters=sum(p.numel() for p in model.parameters()),
                steps=steps,
                seed=seed,
                mode=mode,
                fold=fold,
            )
        )
    )
    return rows


def run():
    dev = lock_gpu(0.22)
    meta = pd.read_csv(M / "sections.csv")
    meta = meta[(meta.platform == "Visium") | (meta.registered == True)]
    while not all((E / (s + ".npz")).exists() for s in meta.section):
        print(
            time.strftime("%T"),
            "waiting for paired sections",
            sum((E / (s + ".npz")).exists() for s in meta.section),
            "of",
            len(meta),
            flush=True,
        )
        time.sleep(25)
    hvg = json.loads((M / "fold_hvg.json").read_text())
    z = np.load(T / "genes.npz")
    args = [z[k].tolist() for k in ["always", "anchors", "union"]]
    bag = tensors(meta, dev)
    tables = []
    for mode in MODELS:
        donors = (
            sorted(meta[meta.platform == "Visium"].donor.unique())
            if mode != "joint"
            else sorted(meta.donor.unique())
        )
        for fold in [
            *donors,
            *(["exclude_A", "exclude_B"] if mode == "context" else []),
            "ALL",
        ]:
            path = F / mode / fold
            if not (path / "design.json").is_file():
                tm = time.time()
                rows = train(bag, fold, mode, dev, hvg, *args)
                print(
                    time.strftime("%T"),
                    mode,
                    fold,
                    "seconds",
                    round(time.time() - tm, 2),
                    rows[:1],
                    flush=True,
                )
            if fold != "ALL":
                tables.append(pd.read_csv(path / "scores.csv.gz"))
        pd.concat(tables, ignore_index=True).to_csv(
            R / "expression_scores.csv.gz", index=False, float_format="%.7g"
        )
    print("finished", len(tables), "folds", flush=True)


if __name__ == "__main__":
    run()
