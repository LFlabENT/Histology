"""Recover on-tissue barcodes, spot geometry and patient groups from GEO and the original supplement."""

from pathlib import Path
import io, gzip, tarfile, h5py, numpy as np, pandas as pd, json, cv2, scipy.sparse as sp, tifffile as tif, sys, re

G = Path("data/raw/geo")
X = G / "xenium"
P = Path("data/processed/spatial")
P.mkdir(exist_ok=True, parents=True)
M = Path("data/metadata")
cv2.setNumThreads(1)


def matrix(f):
    with h5py.File(f, "r") as h:
        d = h["matrix"]
        mat = sp.csc_matrix(
            (d["data"][:].astype("f"), d["indices"][:], d["indptr"][:]),
            shape=d["shape"][:],
        ).T.tocsr()
        b = d["barcodes"].asstr()[:]
        g = d["features/name"].asstr()[:]
        kind = d["features/feature_type"].asstr()[:]
        ok = (kind == "Gene Expression") & (~pd.Series(g).duplicated().to_numpy())
        return mat[:, ok], np.array(b, str), np.array(g[ok], str)


def write(s, mat, g, b, xy, meta):
    sp.save_npz(P / (s + "_counts.npz"), mat, compressed=True)
    np.savez(
        P / (s + "_loc.npz"),
        xy=xy.astype("f"),
        genes=g,
        barcode=b,
        total=np.asarray(mat.sum(1)).ravel(),
    )
    meta.update(section=s, spots=len(xy), ngenes=len(g), reads=int(mat.sum()))
    (P / (s + ".json")).write_text(json.dumps(meta))
    print(s, meta["donor"], len(xy), len(g), int(mat.sum()), flush=True)


def vis(sid):
    with tarfile.open(G / ("GSE" + sid + "_RAW.tar")) as tar:
        names = tar.getnames()
        for s in sorted(set(t[:10] for t in names)):
            if (P / (s + ".json")).exists():
                continue

            def contents(suffix):
                data = tar.extractfile(
                    next(
                        x for x in names if x.startswith(s + "_") and x.endswith(suffix)
                    )
                ).read()
                return gzip.decompress(data) if suffix.endswith(".gz") else data

            data = contents("_tissue_hires_image.png.gz")
            (P / (s + ".png")).write_bytes(data)
            img = cv2.imdecode(np.frombuffer(data, "u1"), 1)
            scal = json.loads(contents("_scalefactors_json.json.gz"))
            scale = scal["tissue_hires_scalef"]
            mpp = 55 / scal["spot_diameter_fullres"] / scale
            mat, b, g = matrix(io.BytesIO(contents("_filtered_feature_bc_matrix.h5")))
            pos = pd.read_csv(
                io.BytesIO(contents("_tissue_positions_list.csv.gz")),
                header=None,
                index_col=0,
            ).loc[b]
            assert (pos[1].astype(int) == 1).all()
            pix = pos[[5, 4]].astype(float).values * scale
            assert (
                (pix > 0).all()
                and (pix[:, 0] < img.shape[1]).all()
                and (pix[:, 1] < img.shape[0]).all()
            )
            desc = (M / (s + ".txt")).read_text()
            if sid == "181300":
                patient = (
                    "A" + re.search(r"unique patient number .upn.: (\d+)", desc)[1]
                )
            else:
                # Supplementary Table 1, doi:10.1038/s41467-023-40271-4, downloaded PDF archived locally.
                idx = int(re.search(r"!Sample_title = sample_(\d+)", desc)[1])
                patient = "B" + str([1, 2, 3, 4, 5, 6, 7, 7, 8, 8, 9, 10][idx - 1])
            valid = np.asarray(mat.sum(1)).ravel() >= 100
            write(
                s,
                mat[valid],
                g,
                b[valid],
                pix[valid] * mpp,
                dict(
                    donor=patient,
                    cohort=sid,
                    platform="Visium",
                    mpp=mpp,
                    original=len(b),
                    image=True,
                    width=img.shape[1],
                    height=img.shape[0],
                ),
            )


def xen():
    for f in sorted(X.glob("*.h5")):
        s = f.name[:10]
        desc = (M / (s + ".txt")).read_text()
        if "Ameloblastoma" in desc:
            continue
        assert "HNSCC tumor" in desc
        donor = "X" + re.search(r"!Sample_title = Patient (\d+)", desc)[1]
        imgpath = next(X.glob(s + "*.tif.gz"), None)
        if not (P / (s + ".json")).exists():
            mat, b, g = matrix(f)
            cells = pd.read_parquet(
                gzip.open(next(X.glob(s + "*_cells.parquet.gz")))
            ).set_index("cell_id")
            cells.index = [
                x.decode() if isinstance(x, bytes) else x for x in cells.index
            ]
            cells = cells.loc[b]
            xy = cells[["x_centroid", "y_centroid"]].to_numpy(float)
            grid, ids, nums = np.unique(
                (xy // 100).astype(int), axis=0, return_inverse=True, return_counts=True
            )
            ids = ids.ravel()
            op = sp.csr_matrix(
                (np.ones(len(b), dtype="f"), (ids, np.arange(len(b)))),
                shape=(len(grid), len(b)),
            )
            sums = op @ mat
            valid = (nums >= 8) & (np.asarray(sums.sum(1)).ravel() >= 30)
            cen = grid * 100.0 + 50
            np.save(P / (s + "_cells.npy"), xy.astype("f"))
            write(
                s,
                sums[valid],
                g,
                np.arange(len(grid))[valid],
                cen[valid],
                dict(
                    donor=donor,
                    cohort="300147",
                    platform="Xenium",
                    cells=len(b),
                    image=bool(imgpath),
                    mpp=None,
                    original=len(grid),
                ),
            )
        if imgpath and not (P / (s + "_he.png")).exists():
            raw = tif.imread(io.BytesIO(gzip.open(imgpath).read()), maxworkers=2)
            assert raw.ndim == 3 and raw.shape[-1] >= 3
            img = cv2.resize(
                raw[:, :, :3],
                (round(raw.shape[1] / 6), round(raw.shape[0] / 6)),
                interpolation=cv2.INTER_AREA,
            )
            cv2.imwrite(str(P / (s + "_he.png")), img[:, :, ::-1])
            print(s, raw.shape, flush=True)
            del raw


def inventory():
    df = pd.DataFrame([json.loads(s.read_text()) for s in sorted(P.glob("GSM*.json"))])
    df.to_csv(M / "sections.csv", index=False)
    print(
        df.groupby("cohort").agg(
            {"spots": "sum", "donor": "nunique", "section": "size", "image": "sum"}
        )
    )


if __name__ == "__main__":
    for series in ["181300", "208253"]:
        vis(series)
    xen()
    inventory()
