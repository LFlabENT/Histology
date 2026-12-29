"""CPTAC-HNSCC, IDC v26. Only diagnostic HE slides explicitly labelled tumor.
Do not mix normal/unspecified slides into external validation.
"""

from pathlib import Path
from importlib.resources import files as package_files
import os, requests, concurrent.futures as cf, json, hashlib, io, csv, sys, time
import pydicom as dcm, numpy as np, cv2, xml.etree.ElementTree as ET
from pydicom.encaps import generate_frames
import pandas as pd

ROOT = Path("data/raw/external")
ROOT.mkdir(exist_ok=True, parents=True)
M = Path("data/metadata")
P = M / "cptac_index.csv"
if not P.exists():
    a = pd.read_parquet(
        package_files("idc_index_data") / "idc_index.parquet",
        filters=[("collection_id", "=", "cptac_hnscc")],
    )
    a[a.Modality == "SM"].to_csv(P, index=False)


def fetch(u, n=None):
    for i in range(5):
        try:
            r = requests.get(
                u, headers={"Range": f"bytes=0-{n - 1}"} if n else {}, timeout=70
            )
            if r.ok:
                return r.content
        except:
            pass
        time.sleep(i * 2 + 1)
    raise ValueError(u)


def run(row):
    pid = row["PatientID"]
    uid = row["crdc_series_uuid"]
    name = pid + "_" + uid
    side = ROOT / (name + ".json")
    png = ROOT / (name + ".png")
    if side.exists() and png.exists():
        return
    u = "https://" + row["aws_bucket"] + ".s3.amazonaws.com/"
    tree = ET.fromstring(fetch(u + "?list-type=2&prefix=" + uid + "/"))
    levels = []
    for ent in tree.findall("{*}Contents"):
        key = ent.findtext("{*}Key")
        url = u + key
        size = int(ent.findtext("{*}Size"))
        if size < 60000:
            continue
        h = dcm.filereader.read_partial(
            io.BytesIO(fetch(url, 65536)),
            stop_when=lambda tag, vr, size: int(tag) > 0x00480008,
        )
        typ = str(h.ImageType)
        if "VOLUME" not in typ:
            continue
        try:
            mpp = (
                float(
                    h.SharedFunctionalGroupsSequence[0]
                    .PixelMeasuresSequence[0]
                    .PixelSpacing[0]
                )
                * 1000
            )
        except Exception:
            mpp = float(h.ImagedVolumeWidth) * 1000 / int(h.TotalPixelMatrixColumns)
        levels.append((mpp, url, size, ent.findtext("{*}ETag").strip('"')))
    if "--test" in sys.argv:
        print(pid, [round(z[0], 3) for z in levels], flush=True)
    mpp, url, size, etag = min(levels, key=lambda t: abs(np.log(t[0] / 4.05)))
    if not 0.9 < mpp < 12 or size > 180e6:
        raise ValueError(str(levels)[:180])
    b = fetch(url)
    assert len(b) == size and ("-" in etag or hashlib.md5(b).hexdigest() == etag)
    h = dcm.dcmread(io.BytesIO(b))
    nr = int(h.TotalPixelMatrixRows)
    nc = int(h.TotalPixelMatrixColumns)
    th = int(h.Rows)
    tw = int(h.Columns)
    nx = int(np.ceil(nc / tw))
    ny = int(np.ceil(nr / th))
    assert (
        nx * ny == int(h.NumberOfFrames)
        and getattr(h, "DimensionOrganizationType", "TILED_FULL") == "TILED_FULL"
    )
    x = np.zeros((ny * th, nx * tw, 3), np.uint8)
    for i, jpeg in enumerate(generate_frames(h.PixelData, number_of_frames=nx * ny)):
        tile = cv2.imdecode(np.frombuffer(jpeg, "u1"), cv2.IMREAD_COLOR)
        y = (i // nx) * th
        z = (i % nx) * tw
        x[y : y + th, z : z + tw] = tile
    x = x[:nr, :nc]
    original = mpp
    if mpp < 3.0:
        x = cv2.resize(
            x, (round(nc * mpp / 4), round(nr * mpp / 4)), interpolation=cv2.INTER_AREA
        )
        mpp = 4.0
    ok, buf = cv2.imencode(".png", x, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    assert ok
    png.write_bytes(buf)
    meta = dict(
        case=pid,
        id=uid,
        source=url,
        md5=etag,
        bytes=size,
        mpp=mpp,
        mpp_selected=original,
        available_mpp=[u[0] for u in levels],
        width=x.shape[1],
        height=x.shape[0],
        sha256=hashlib.sha256(buf).hexdigest(),
    )
    side.write_text(json.dumps(meta))
    print(time.strftime("%T"), "OK", pid, x.shape, mpp, flush=True)


def safe(x):
    try:
        run(x)
    except Exception as e:
        print("FAIL", x["PatientID"], repr(e)[:180], flush=True)
        if "--test" in sys.argv:
            raise


if __name__ == "__main__":
    cv2.setNumThreads(1)
    a = [x for x in csv.DictReader(P.open()) if x["SeriesDescription"] == "HE tumor"]
    with cf.ThreadPoolExecutor(5) as pool:
        list(pool.map(safe, a[:3] if "--test" in sys.argv else a))
