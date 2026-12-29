"""Geometry-only Xenium alignment (exploratory). No genes, outcomes or model predictions in registration."""

from spatial import *
import math

N = 320


def resize(img):
    return cv2.resize(img, (N, N), interpolation=cv2.INTER_AREA)


def score(a, b):
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-7))


def dice(a, b):
    return float(2 * (a & b).sum() / max(1, a.sum() + b.sum()))


def centroid(m):
    y, x = np.nonzero(m)
    v = np.array([x.mean(), y.mean()])
    return v, np.sqrt(x.var() + y.var())


def align(s):
    img = cv2.cvtColor(cv2.imread(str(P / (s + "_he.png"))), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    cells = np.load(P / (s + "_cells.npy"))
    u = max(cells.max() / 285, 8.0)
    n = np.zeros((N, N), "f")
    x, y = (cells / u).astype(int).T
    np.add.at(n, (y, x), 1)
    dens = cv2.GaussianBlur(n, (0, 0), 1.8)
    src = (dens > np.percentile(dens[dens > 0], 95) * 0.10).astype("f")
    src = cv2.morphologyEx(src, cv2.MORPH_CLOSE, np.ones((5, 5), "u1"))
    v = N / max(w, h)
    rs = cv2.resize(img, None, fx=v, fy=v, interpolation=cv2.INTER_AREA)
    canvas = np.full((N, N, 3), 255, "u1")
    canvas[: len(rs), : rs.shape[1]] = rs
    optical = (canvas[:, :, 0].astype("f") + canvas[:, :, 2]) / 2 - canvas[:, :, 1]
    optical = cv2.GaussianBlur(optical, (0, 0), 1.2)
    ref = (optical > max(5, np.percentile(optical, 96) * 0.19)).astype("f")
    ref = cv2.morphologyEx(ref, cv2.MORPH_CLOSE, np.ones((6, 6), "u1"))
    aa, sa = centroid(src)
    bb, sb = centroid(ref)
    scl = sb / sa
    yy = cv2.GaussianBlur(ref, (0, 0), 3)
    xx = cv2.GaussianBlur(src, (0, 0), 3)

    def warp(a, m):
        return cv2.warpAffine(a, m, (N, N))

    candidates = []
    for flip in [1, -1]:
        for angle in range(0, 360, 5):
            A = cv2.getRotationMatrix2D((0.0, 0.0), angle, scl)[:, :2] @ np.diag(
                [flip, 1]
            )
            m = np.c_[A, bb - A @ aa].astype("f")
            q = score(warp(xx, m), yy)
            candidates.append((q, angle, flip, m))
    best = (-1, None)
    chosen = []
    for q, angle, flip, m in sorted(candidates, key=lambda z: -z[0]):
        if any(
            a[1] == flip and abs((angle - a[0] + 180) % 360 - 180) < 35 for a in chosen
        ):
            continue
        chosen.append((angle, flip))
        for a, b in [(xx, yy), (src, ref)]:
            try:
                _, m = cv2.findTransformECC(
                    a,
                    b,
                    m,
                    cv2.MOTION_AFFINE,
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5),
                    None,
                    5,
                )
            except cv2.error:
                pass
        if np.linalg.cond(m[:, :2]) > 1.30:
            continue
        wt = warp(src, m)
        q = dice(wt > 0.5, ref > 0.5)
        if q > best[0]:
            best = q, m.copy()
        if len(chosen) >= 4:
            break
    q, m = best
    if m is None:
        print("NO REGISTRATION", s)
        return
    # Correlate residual cellularity detail with H&E optical contrast within the tissue.
    d1 = warp(dens, m)
    sel = (warp(src, m) > 0.5) & (ref > 0.5)
    d2 = optical

    def residual(z):
        return (z - cv2.GaussianBlur(z, (0, 0), 6))[sel]

    detail = np.corrcoef(residual(d1), residual(d2))[0, 1]
    xy = np.load(P / (s + "_loc.npz"))["xy"]
    pts = xy / u @ m[:, :2].T + m[:, 2]
    inside = (
        (pts[:, 0] >= 0)
        & (pts[:, 1] >= 0)
        & (pts[:, 0] < rs.shape[1])
        & (pts[:, 1] < rs.shape[0])
    )
    good = float(inside.mean())
    ok = bool(q >= 0.80 and good >= 0.90 and detail >= 0.10)
    meta = json.loads((P / (s + ".json")).read_text())
    meta.update(
        dice=q, detail=detail, inside=good, registered=ok, transform=m.tolist(), mpp=3.5
    )
    # Map the H&E image onto a 3.5 um raster in the native Xenium coordinate system.
    t = m.copy()
    t[:, :2] *= 3.5 / (u * v)
    t[:, 2] /= v
    dst = cv2.warpAffine(
        img,
        t,
        tuple((np.maximum(cells.max(0), xy.max(0)) / 3.5 + 3).astype(int)),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderValue=(255, 255, 255),
    )
    cv2.imwrite(str(P / (s + ".png")), dst[:, :, ::-1])
    overlay = canvas.copy()
    outline = cv2.findContours(
        (warp(src, m) > 0.5).astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    cv2.drawContours(overlay, outline, -1, (10, 132, 120), 1)
    cv2.putText(
        overlay,
        f"{s[-3:]} D={q:.2f} r={detail:.2f}",
        (3, N - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        (10, 23, 70),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(P / (s + "_qc.png")), overlay[:, :, ::-1])
    p = P / (s + ".json")
    p.with_suffix(".tmp").write_text(json.dumps(meta))
    p.with_suffix(".tmp").replace(p)
    print(s, round(q, 3), round(detail, 3), round(good, 3), ok, flush=True)


if __name__ == "__main__":
    for f in sorted(P.glob("*_he.png")):
        if not (P / (f.name[:10] + "_qc.png")).exists():
            align(f.name[:10])
    inventory()
    panels = [cv2.imread(str(f)) for f in sorted(P.glob("*_qc.png"))]
    while len(panels) % 4:
        panels.append(panels[0] * 0 + 255)
    cv2.imwrite(
        "data/metadata/registration_qc.png",
        np.vstack([np.hstack(panels[i : i + 4]) for i in range(0, len(panels), 4)]),
    )
