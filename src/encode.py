"""Locked feature extraction. No outcome data, no target labels, no cohort-estimated reference stain."""

from device import torch, lock_gpu
from pathlib import Path
import cv2, numpy as np, os, sys, json, time, traceback, hashlib
from torch.nn import functional as F

cv2.setNumThreads(1)
D = Path("data")
P = D / "processed/spatial"
E = D / "processed/features"
E.mkdir(exist_ok=True, parents=True)


def backbone(dev):
    hub = Path(torch.hub.get_dir())
    m = torch.hub.load(
        os.getenv("DINO_REPO", str(hub / "facebookresearch_dinov2_main")),
        "dinov2_vits14",
        source="local",
        pretrained=False,
    )
    w = Path(
        os.getenv("DINO_WEIGHTS", str(hub / "checkpoints/dinov2_vits14_pretrain.pth"))
    )
    if (
        hashlib.sha256(w.read_bytes()).hexdigest()
        != "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
    ):
        raise ValueError("Unexpected DINOv2 ViT-S/14 checkpoint")
    m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
    (D / "metadata/dino.json").write_text(
        json.dumps(
            {
                "model": "dinov2_vits14",
                "source": "https://github.com/facebookresearch/dinov2",
                "weights": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
                "sha256": hashlib.sha256(w.read_bytes()).hexdigest(),
            }
        )
    )
    return m.eval().to(dev)


def macenko(rgb):
    # Fit directions using a regular subsample, fixed target matrix and stain concentrations.
    r = rgb[::5, ::5].reshape(-1, 3).astype("f")
    z = -np.log((r + 1) / 256)
    z = z[(z > 0.14).all(1) & (z < 3.5).all(1)]
    if len(z) < 120:
        return np.eye(3, dtype="f"), False
    U = np.linalg.eigh(np.cov(z.T))[1][:, [2, 1]]
    if U[:, 0].sum() < 0:
        U[:, 0] *= -1
    v = z @ U
    theta = np.arctan2(v[:, 1], v[:, 0])
    a, b = np.percentile(theta, [1, 99])
    H = U @ np.array([[np.cos(a), np.cos(b)], [np.sin(a), np.sin(b)]])
    if H[0, 0] < H[0, 1]:
        H = H[:, ::-1]
    if np.linalg.cond(H) > 30:
        return np.eye(3, dtype="f"), False
    inv = np.linalg.pinv(H)
    mx = np.percentile(z @ inv.T, 99, axis=0).clip(0.15, None)
    ref = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
    W = ref @ np.diag([1.9705, 1.0308] / mx) @ inv
    return W.T.astype("f"), True


def grid(rgb, mpp):
    # Candidate-centred non-overlapping cells; QC uses local fraction of tissue, ink and texture.
    h, w = rgb.shape[:2]
    step = 100 / mpp
    y, x = np.mgrid[step / 2 : h : step, step / 2 : w : step]
    x = x.ravel().astype(int)
    y = y.ravel().astype(int)
    small = cv2.resize(rgb, (w // 3, h // 3), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    t = (hsv[:, :, 1] > 17) & (gray < 237) & (gray > 28)
    ink = ((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 119) & (hsv[:, :, 1] > 110)) | (
        (gray < 33) & (hsv[:, :, 1] > 75)
    )
    a, b = (y // 3).clip(0, len(gray) - 1), (x // 3).clip(0, gray.shape[1] - 1)
    k = max(3, round(step / 3))

    def avg(p):
        return cv2.blur(p.astype("f"), (k, k))[a, b]

    tissue = avg(t) > 0.36
    exc = avg(ink) > 0.14
    sd = (avg(gray.astype("f") ** 2) - avg(gray) ** 2).clip(0) ** 0.5
    flat = (sd < 3) | (avg(gray) < 54)
    ok = tissue & ~exc & ~flat
    qc = {
        "grid": len(x),
        "tissue": int(tissue.sum()),
        "ink": int((tissue & exc).sum()),
        "flat": int((tissue & ~exc & flat).sum()),
        "kept": int(ok.sum()),
    }
    return np.stack([x[ok], y[ok]], axis=1).astype("f"), qc


@torch.inference_mode()
def encode(s, model, dev):
    p = E / (s.stem + ".npz")
    if p.exists():
        return
    d = json.loads(s.read_text())
    spatial = s.parent == P
    if spatial and (
        not d.get("image")
        or (d.get("platform") == "Xenium" and not d.get("registered"))
    ):
        return
    t = time.time()
    rgb = cv2.cvtColor(cv2.imread(str(s.with_suffix(".png"))), cv2.COLOR_BGR2RGB)
    mpp = d["mpp"]
    if spatial:
        coords = np.load(P / (s.stem + "_loc.npz"))["xy"]
        pixels = coords / mpp
        qc = {"kept": len(coords)}
    else:
        pixels, qc = grid(rgb, mpp)
        coords = pixels * mpp
    assert len(coords) >= 25, (s.name, qc)
    W, norm = macenko(rgb)
    W = torch.from_numpy(W).to(dev)
    qc["macenko"] = norm
    r = max(8, round(112 / mpp))
    img = torch.from_numpy(
        cv2.copyMakeBorder(rgb, r, r, r, r, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    ).to(dev)
    u = torch.arange(2 * r, device=dev, dtype=torch.long)
    mu = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    res = []
    for z in range(0, len(pixels), 400):
        q = torch.from_numpy(np.rint(pixels[z : z + 400]).astype("int64")).to(dev)
        x = img[
            q[:, 1, None, None] + u[None, :, None],
            q[:, 0, None, None] + u[None, None, :],
        ].float()
        y = (torch.log((x + 1) / 256) @ W).clamp(-6, 0).exp()
        x = torch.cat([y, x / 255], dim=0).permute(0, 3, 1, 2)
        # 224 micrometre field of view, 8 by 8 ViT tokens. Same interpolation across datasets.
        x = (
            F.interpolate(x, (112, 112), mode="bilinear", align_corners=False) - mu
        ) / sd
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x.contiguous()).view(2, len(q), -1)
        assert torch.isfinite(out).all()
        res.append(out.half().cpu().numpy())
    out = np.concatenate(res, axis=1)
    with p.with_suffix(".tmp").open("wb") as h:
        np.savez(
            h,
            xy=coords,
            norm=out[0],
            raw=out[1],
            qc=json.dumps(qc),
            mpp=mpp,
            case=d.get("case", d.get("donor")),
        )
    p.with_suffix(".tmp").replace(p)
    print(
        time.strftime("%T"),
        "OK",
        s.stem,
        len(coords),
        round(time.time() - t, 2),
        flush=True,
    )


if __name__ == "__main__":
    dev = lock_gpu(0.36)
    model = backbone(dev)
    bad = set()
    while True:
        todo = [
            *sorted(P.glob("GSM*.json")),
            *sorted((D / "raw/external").glob("*.json")),
            *sorted((D / "raw/slide").glob("*.json")),
        ]
        for s in todo:
            if s in bad:
                continue
            try:
                encode(s, model, dev)
            except Exception:
                bad.add(s)
                print("FAIL", s, flush=True)
                traceback.print_exc()
        if "--watch" not in sys.argv or Path("logs/stop_dino").exists():
            break
        time.sleep(18)
