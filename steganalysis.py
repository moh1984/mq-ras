"""
Preliminary detectability test (Roadmap R2) with a classical detector.

Detector : SPAM-686 features (Pevny, Bas, Fridrich, IEEE TIFS 2010; second-order,
           T = 3) + ensemble of Fisher linear discriminants on random feature
           subspaces (in the spirit of Kodovsky et al., IEEE TIFS 2012).
Protocol : paired cover/stego sets; 5-fold cross-validation GROUPED BY SOURCE
           IMAGE (no crop of a test source image is seen in training).
Metric   : P_E = min over thresholds of (P_FA + P_MD)/2  (0.5 = random guessing).
Scenarios: "png"   - warden inspects the lossless stego before upload
           "jpeg75"- warden inspects images after the channel (JPEG QF 75),
                     covers compressed identically.

Note: SPAM is far weaker than SRNet / rich models; a high P_E here is only a
necessary condition for security, not evidence of it.
"""
import io
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from skimage import data, color
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_curve

import mqrdm
import baseline_lsb as lsb

OUT = os.path.dirname(os.path.abspath(__file__))
SIZE, STRIDE, CAP = 256, 64, 80          # crops per source capped at CAP


# ---------------------------------------------------------------- data
def cover_set():
    """Covers. If the environment variable COVER_DIR points to a folder of
    grayscale images (e.g. BOSSbase 1.01 PGMs), use those instead: each image is
    centre-cropped / resized to 256x256 and forms its own group."""
    cdir = os.environ.get("COVER_DIR")
    if cdir:
        files = sorted(f for f in os.listdir(cdir) if f.lower().endswith((".pgm", ".png", ".tif", ".tiff", ".bmp", ".jpg")))
        lim = int(os.environ.get("COVER_LIMIT", "0")) or len(files)
        imgs = []
        for f in files[:lim]:
            im = Image.open(os.path.join(cdir, f)).convert("L")
            im = im.resize((SIZE, SIZE), Image.BICUBIC) if im.size != (SIZE, SIZE) else im
            imgs.append(np.array(im))
        return imgs, np.arange(len(imgs))
    names = ["camera", "astronaut", "coffee", "chelsea", "rocket", "coins", "moon", "grass",
             "gravel", "brick", "hubble_deep_field", "immunohistochemistry", "clock", "cat",
             "retina", "colorwheel"]
    rng = np.random.default_rng(0)
    imgs, groups = [], []
    for g, n in enumerate(names):
        im = getattr(data, n)()
        if im.ndim == 3:
            im = (color.rgb2gray(im[..., :3]) * 255).round().astype(np.uint8)
        crops = []
        for y in range(0, im.shape[0] - SIZE + 1, STRIDE):
            for x in range(0, im.shape[1] - SIZE + 1, STRIDE):
                c = im[y:y + SIZE, x:x + SIZE]
                if c.std() > 5:
                    crops.append(c)
        if len(crops) > CAP:
            crops = [crops[i] for i in rng.choice(len(crops), CAP, replace=False)]
        for c in crops:                       # 2 orientations -> more variety per source
            for v in (c, np.rot90(c).copy()):
                imgs.append(np.ascontiguousarray(v))
                groups.append(g)
    return imgs, np.array(groups)


def jpeg(img, q):
    b = io.BytesIO()
    Image.fromarray(img).save(b, "JPEG", quality=q)
    b.seek(0)
    return np.array(Image.open(b))


# ---------------------------------------------------------------- SPAM-686
T = 3


def _markov2(D1, D2, D3):
    """P(D3 | D1, D2) for differences clipped to [-T, T]; returns 343 values."""
    k = 2 * T + 1
    a, b, c = (np.clip(x, -T, T).ravel() + T for x in (D1, D2, D3))
    joint = np.bincount((a * k + b) * k + c, minlength=k ** 3).reshape(k, k, k).astype(np.float64)
    marg = joint.sum(axis=2, keepdims=True)
    return np.divide(joint, marg, out=np.zeros_like(joint), where=marg > 0).ravel()


def _horiz(X):          # left-to-right differences, triplets along rows
    D = X[:, :-1] - X[:, 1:]
    return _markov2(D[:, :-2], D[:, 1:-1], D[:, 2:])


def _diag(X):           # main-diagonal differences, triplets along the diagonal
    D = X[:-1, :-1] - X[1:, 1:]
    return _markov2(D[:-2, :-2], D[1:-1, 1:-1], D[2:, 2:])


def spam686(img):
    X = img.astype(np.int32)
    straight = [_horiz(X), _horiz(X[:, ::-1]), _horiz(X.T), _horiz(X.T[:, ::-1])]
    diag = [_diag(X), _diag(X[::-1, ::-1]), _diag(X[:, ::-1]), _diag(X[::-1, :])]
    return np.concatenate([np.mean(straight, 0), np.mean(diag, 0)])


# ---------------------------------------------------------------- classifier
def pe_cv(Fc, Fs, groups, seed=0):
    X = np.vstack([Fc, Fs])
    y = np.r_[np.zeros(len(Fc)), np.ones(len(Fs))]
    g = np.r_[groups, groups]
    scores = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        clf = BaggingClassifier(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                                n_estimators=31, max_features=0.35, bootstrap=True, random_state=seed)
        clf.fit((X[tr] - mu) / sd, y[tr])
        scores[te] = clf.predict_proba((X[te] - mu) / sd)[:, 1]
    fpr, tpr, _ = roc_curve(y, scores)
    return float(np.min(0.5 * (fpr + 1 - tpr)))


# ---------------------------------------------------------------- experiment
def main():
    t0 = time.time()
    covers, groups = cover_set()
    print(f"{len(covers)} covers from {len(set(groups))} source images", flush=True)
    feats = {}
    feats[("cover", "png")] = np.array([spam686(c) for c in covers])
    feats[("cover", "jpeg75")] = np.array([spam686(jpeg(c, 75)) for c in covers])
    print(f"cover features {time.time() - t0:.0f}s", flush=True)

    p = mqrdm.Params()
    configs = [("LSB sanity (0.5 bpp)", "lsb_bpp", 0.5)]
    for mb in (64, 192, 320):
        configs += [(f"LSB, {mb} B", "lsb", mb), (f"MQ-RDM, {mb} B", "mq", mb)]
    print("MQ-RDM max message on 256x256:", mqrdm.max_message_bytes((SIZE, SIZE), p), "bytes")

    results = []
    for label, kind, amount in configs:
        Fs = {"png": [], "jpeg75": []}
        bpps = []
        for k, c in enumerate(covers):
            rng = np.random.default_rng(10_000 + k)
            pw = f"k{k}"
            if kind == "lsb_bpp":           # plain random LSB at a fixed rate, sanity check
                st = c.copy().ravel()
                idx = rng.permutation(st.size)[:int(amount * st.size)]
                st[idx] = (st[idx] & 0xFE) | rng.integers(0, 2, idx.size, dtype=np.uint8)
                st = st.reshape(c.shape)
                bpps.append(amount)
            elif kind == "lsb":
                st, info = lsb.embed(c, rng.bytes(amount), pw)
                bpps.append(info["bpp"])
            else:
                st, info = mqrdm.embed(c, rng.bytes(amount), pw, p)
                bpps.append(info["bpp"])
            Fs["png"].append(spam686(st))
            Fs["jpeg75"].append(spam686(jpeg(st, 75)))
        row = dict(config=label, bpp=float(np.mean(bpps)))
        for sc in ("png", "jpeg75"):
            row[f"pe_{sc}"] = pe_cv(feats[("cover", sc)], np.array(Fs[sc]), groups)
        results.append(row)
        print(f"{label:22s} bpp={row['bpp']:.4f}  P_E(png)={row['pe_png']:.3f}  "
              f"P_E(jpeg75)={row['pe_jpeg75']:.3f}   [{time.time() - t0:.0f}s]", flush=True)

    with open(os.path.join(OUT, "steganalysis_results.json"), "w") as f:
        json.dump(dict(n_covers=len(covers), n_sources=int(len(set(groups))), results=results), f, indent=1)


if __name__ == "__main__":
    main()
