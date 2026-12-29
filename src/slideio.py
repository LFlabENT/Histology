"""Read only the matching scale of an open GDC pyramidal SVS via byte ranges."""

from pathlib import Path
import subprocess, os, json, io, time, requests, sys, math, random, re, hashlib, concurrent.futures as futures
import pandas as pd, numpy as np, cv2, tifffile

D = Path("data")
M = D / "metadata"
P = D / "processed"
R = D / "raw/slide"
cv2.setNumThreads(1)


class Remote(io.RawIOBase):
    def __init__(self, row):
        self.url = "https://api.gdc.cancer.gov/data/" + row["id"]
        self.length = row["file_size"]
        self.pos = 0
        self.session = requests.Session()
        self.cache = []
        self.bytes = 0
        self.queries = 0
        self.name = row["file_name"]

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, p, whence=0):
        self.pos = [p, self.pos + p, self.length + p][whence]
        return self.pos

    def load(self, i, j):
        assert 0 <= i < j <= self.length and j - i < 185 * 1024**2, (i, j, self.length)
        if os.environ.get("GDC_CURL", "0") == "1":
            data = subprocess.check_output(
                [
                    "curl",
                    "--http1.1",
                    "--retry",
                    "4",
                    "--max-time",
                    "150",
                    "--connect-timeout",
                    "18",
                    "--retry-all-errors",
                    "--max-filesize",
                    str(j - i),
                    "-fsSL",
                    "-r",
                    f"{i}-{j - 1}",
                    self.url,
                ]
            )
            if len(data) != j - i:
                raise ValueError(("truncated range", len(data), j - i))
            self.cache.append((i, j, data))
            self.queries += 1
            self.bytes += len(data)
            return data
        for retry in range(4):
            try:
                with self.session.get(
                    self.url,
                    headers={
                        "Range": f"bytes={i}-{j - 1}",
                        "Accept-Encoding": "identity",
                    },
                    stream=True,
                    timeout=(20, 95),
                ) as r:
                    if r.status_code != 206 or r.headers.get("Content-Range", "").split(
                        "/"
                    )[-1] != str(self.length):
                        raise ValueError(
                            (r.status_code, r.headers.get("Content-Range"))
                        )
                    data = r.content
                    if len(data) != j - i:
                        raise ValueError(len(data))
                    self.bytes += len(data)
                    self.queries += 1
                    self.cache.append((i, j, data))
                    return data
            except Exception as e:
                if retry == 3:
                    raise
                time.sleep(3 * (retry + 1))

    def read(self, n=-1):
        if n < 0:
            n = self.length - self.pos
        i = self.pos
        j = min(i + n, self.length)
        if i >= j:
            return b""
        self.pos = j
        for low, high, b in reversed(self.cache):
            if i >= low and j <= high:
                return b[i - low : j - low]
        if i < 16:
            k = 64
        elif self.length - i < 256000:
            k = self.length
        else:
            k = min(self.length, max(i + 32768, j))
        return self.load(i, max(j, k))[: j - i]

    def readinto(self, v):
        b = self.read(len(v))
        v[: len(b)] = b
        return len(b)


def records():
    return sorted(
        [
            a
            for a in json.load(open(M / "TCGA-HNSC.json"))["data"]["hits"]
            if "-DX" in a["file_name"] and a["file_name"].lower().endswith(".svs")
        ],
        key=lambda a: a["file_name"],
    )


def one(s, debug=False):
    name = s["file_name"]
    who = s["cases"][0]["submitter_id"]
    p = R / (s["id"] + ".png")
    j = R / (s["id"] + ".json")
    if p.exists() and j.exists():
        return
    r = Remote(s)
    with tifffile.TiffFile(r) as tf:
        first = tf.pages[0]
        desc = first.description
        a = re.search(r"MPP\s*=\s*([0-9.]+)", desc)
        b = re.search(r"AppMag\s*=\s*([0-9.]+)", desc)
        if a:
            mpp = float(a[1])
            method = "MPP"
        elif b:
            mpp = 10 / float(b[1])
            method = "AppMag"
        elif first.tags.get("XResolution") and int(
            first.tags["ResolutionUnit"].value
        ) in [2, 3]:
            mpp = {2: 25400, 3: 10000}[int(first.tags["ResolutionUnit"].value)] / float(
                first.tags["XResolution"].value[0] / first.tags["XResolution"].value[1]
            )
            method = "resolution"
        else:
            raise ValueError("no pixel spacing " + desc[:110])
        assert 0.09 < mpp < 1.1, mpp
        opts = [
            (i, x, mpp * first.imagewidth / x.imagewidth)
            for i, x in enumerate(tf.pages)
            if x.is_tiled
            and x.imagewidth > 150
            and (x.imagelength / x.imagewidth) / (first.imagelength / first.imagewidth)
            > 0.97
        ]
        if debug:
            print(
                name,
                "native",
                mpp,
                [
                    (
                        i,
                        x.shape,
                        round(sp, 2),
                        sum(x.databytecounts) // 1000000,
                        int(x.compression),
                    )
                    for i, x, sp in opts
                ],
                flush=True,
            )
        i, pg, res = min(opts, key=lambda a: abs(np.log(a[2] / 4.8)))
        starts = pg.dataoffsets
        ends = np.array(starts) + pg.databytecounts
        assert res >= 0.90 and res <= 16, (res, "spacing", name)
        l = min(starts)
        h = int(max(ends))
        assert h - l < 165 * 1024**2
        r.load(l, h)
        x = pg.asarray(maxworkers=1)
        assert x.ndim == 3 and x.shape[2] >= 3
        x = x[:, :, :3]
        if res < 3.7:
            ww = round(x.shape[1] * res / 4)
            hh = round(x.shape[0] * res / 4)
            x = cv2.resize(x, (ww, hh), interpolation=cv2.INTER_AREA)
            res = 4.0
        ok, buff = cv2.imencode(".png", x[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        assert ok
        p.write_bytes(buff)
        meta = dict(
            case=who,
            id=s["id"],
            name=name,
            source=r.url,
            file_size=s["file_size"],
            original_md5=s["md5sum"],
            mpp_native=mpp,
            scale_source=method,
            level=i,
            mpp=res,
            native_size=[first.imagewidth, first.imagelength],
            width=x.shape[1],
            height=x.shape[0],
            bytes_read=r.bytes,
            requests=r.queries,
            sha256=hashlib.sha256(buff).hexdigest(),
        )
        j.write_text(json.dumps(meta))
        print(
            time.strftime("%T"),
            "OK",
            name,
            round(res, 3),
            x.shape,
            r.bytes,
            r.queries,
            flush=True,
        )


def process(a):
    try:
        one(a, "--test" in sys.argv)
    except Exception as e:
        print("FAIL", a["id"], str(e)[:300], flush=True)


if __name__ == "__main__":
    rows = records()
    if "--test" in sys.argv:
        rows = rows[::95]
    random.Random(410).shuffle(rows)
    with futures.ThreadPoolExecutor(int(os.getenv("THREADS", "5"))) as pool:
        list(pool.map(process, rows))
