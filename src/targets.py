from spatial import *
from programs import *

T = Path("data/processed/targets")
T.mkdir(exist_ok=True)


def norm(x):
    lib = np.asarray(x.sum(1)).ravel().clip(1)
    x = sp.diags(10000 / lib) @ x
    x.data = np.log1p(x.data)
    return x.tocsr()


def prioritise(x):
    # Per-section dispersion residual in 20 gene-mean bins. No held-out donor in HVG selection.
    m = np.asarray(x.mean(0)).ravel()
    v = np.asarray(x.power(2).mean(0)).ravel() - m * m
    ix = np.flatnonzero((m > 0.015) & (np.asarray((x > 0).mean(0)).ravel() > 0.01))
    z = np.full(len(m), -3.0)
    for ids in np.array_split(ix[np.argsort(m[ix])], 20):
        r = np.log(v[ids].clip(1e-5))
        z[ids] = np.clip((r - np.mean(r)) / (r.std() + 1e-5), -3, 3)
    return z.astype("f")


def run():
    meta = pd.read_csv(M / "sections.csv")
    rawgenes = {s: np.load(P / (s + "_loc.npz"))["genes"] for s in meta.section}
    anchors = sorted(set.intersection(*(set(x) for x in rawgenes.values())))
    # Exclude custom TCR clonotypes, spike-ins and controls absent from Visium by intersection.
    (M / "anchors.txt").write_text("\n".join(anchors) + "\n")
    print("shared genes", len(anchors), flush=True)
    visi = meta.loc[meta.platform == "Visium"]
    genes = rawgenes[visi.section.iloc[0]]
    assert all(np.array_equal(rawgenes[s], genes) for s in visi.section)
    gs = {g: i for i, g in enumerate(genes)}
    groups = labels(gs)
    xgroups = labels(anchors)
    (M / "gene_sets.json").write_text(
        json.dumps(dict(Visium=groups, Xenium=xgroups), indent=2)
    )
    disp = []
    for s in visi.section:
        mat = norm(sp.load_npz(P / (s + "_counts.npz")))
        disp.append(prioritise(mat))
    by_donor = pd.DataFrame(np.stack(disp), index=visi.donor).groupby(level=0).mean()
    cons = sorted(set(anchors) | set(g for l in groups.values() for g in l))
    hvg = {}
    for d in [*by_donor.index, "ALL", "exclude_A", "exclude_B"]:
        tr = by_donor.drop(index=d, errors="ignore")
        if d.startswith("exclude_"):
            tr = tr[~tr.index.str.startswith(d[-1])]
        ix = np.argsort(-tr.mean(0).to_numpy())
        hvg[d] = [
            g
            for g in genes[ix]
            if not g.startswith(("MT-", "RPL", "RPS", "AL0", "AC0"))
        ][:1000]
    (M / "fold_hvg.json").write_text(json.dumps(hvg))
    union = sorted(set(cons).union(*map(set, hvg.values())))
    print("cached union", len(union), flush=True)
    for t in meta.itertuples():
        s = t.section
        vis = t.platform == "Visium"
        mat = norm(sp.load_npz(P / (s + "_counts.npz")))
        sel = union if vis else anchors
        g = {u: i for i, u in enumerate(rawgenes[s])}
        x = mat[:, [g[k] for k in sel]].toarray().astype("f")
        names = groups if vis else xgroups
        p = np.column_stack(
            [
                np.asarray(mat[:, [g[k] for k in val]].mean(1)).ravel()
                if val
                else np.zeros(len(x))
                for val in names.values()
            ]
        ).astype("f")
        np.savez(
            T / (s + ".npz"),
            programs=p,
            values=x,
            genes=np.array(sel),
            counts=np.array([len(v) for v in names.values()]),
        )
    np.savez(
        T / "genes.npz",
        always=np.array(cons),
        union=np.array(union),
        anchors=np.array(anchors),
    )


if __name__ == "__main__":
    run()
