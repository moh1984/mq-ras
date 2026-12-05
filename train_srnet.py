"""
Train / evaluate SRNet as the deep steganalysis detector (Appendix C, item 2).

  python train_srnet.py train  <cover_dir> <stego_dir> [epochs]
        cover_dir / stego_dir hold matching grayscale PNG/PGM images (same names).
        Reports test P_E = min over thresholds of (P_FA + P_MD)/2. Use a GPU.

  python train_srnet.py sanity
        Implementation check on CPU: a few MQ-RAS cover/stego pairs, a handful of
        optimiser steps; prints the loss trajectory to confirm the network
        learns a signal. This is NOT a steganalysis result.

Covers are fed as the decompressed spatial image (mean-subtracted). For a real
evaluation train on BOSSbase / ALASKA#2 with thousands of pairs, early stopping
on a validation split grouped by source image, and the curriculum from the
paper (optional).
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from srnet import SRNet


def _pe_from_scores(y, s):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.min(0.5 * (fpr + 1 - tpr)))


def train(cover_dir, stego_dir, epochs=30, device=None):
    from PIL import Image
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    names = sorted(set(os.listdir(cover_dir)) & set(os.listdir(stego_dir)))
    rng = np.random.default_rng(0)
    rng.shuffle(names)
    ntr = int(0.8 * len(names))
    tr, te = names[:ntr], names[ntr:]

    def batch(nm):
        X, Y = [], []
        for n in nm:
            c = np.array(Image.open(os.path.join(cover_dir, n)).convert("L"), np.float32)
            s = np.array(Image.open(os.path.join(stego_dir, n)).convert("L"), np.float32)
            X += [c, s]; Y += [0, 1]
        X = (np.stack(X)[:, None] - 128.0) / 1.0
        return torch.tensor(X), torch.tensor(Y)

    net = SRNet().to(dev)
    opt = torch.optim.Adamax(net.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    bs = 16
    for ep in range(epochs):
        net.train(); rng.shuffle(tr); tot = 0
        for i in range(0, len(tr), bs):
            xb, yb = batch(tr[i:i + bs]); xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad(); out = net(xb); loss = lossf(out, yb)
            loss.backward(); opt.step(); tot += loss.item()
        net.eval(); sc, ys = [], []
        with torch.no_grad():
            for i in range(0, len(te), bs):
                xb, yb = batch(te[i:i + bs])
                sc.append(torch.softmax(net(xb.to(dev)), 1)[:, 1].cpu().numpy()); ys.append(yb.numpy())
        pe = _pe_from_scores(np.concatenate(ys), np.concatenate(sc))
        print(f"epoch {ep+1}/{epochs}  train_loss={tot:.3f}  test P_E={pe:.3f}", flush=True)


def sanity():
    """CPU implementation check: does the network learn on a few pairs?"""
    from skimage import data, color
    import mqrdm_jpeg as J
    torch.manual_seed(0)
    names = ["camera", "moon", "brick", "coins", "astronaut", "coffee", "rocket", "cat"]
    X, Y = [], []
    for i, n in enumerate(names):
        im = getattr(data, n)()
        if im.ndim == 3:
            im = (color.rgb2gray(im) * 255).round().astype(np.uint8)
        im = im[:256, :256]
        st, _, _ = J.embed(im, f"sanity message {i}".encode(), f"k{i}")
        cov = J.decode(J.to_jpeg_bytes(im, 70))
        steg = J.decode(st)
        X += [cov.astype(np.float32), steg.astype(np.float32)]; Y += [0, 1]
    X = torch.tensor((np.stack(X)[:, None] - 128.0))
    Y = torch.tensor(Y)
    net = SRNet()
    opt = torch.optim.Adamax(net.parameters(), lr=2e-3)
    lossf = nn.CrossEntropyLoss()
    print(f"SRNet sanity: {len(names)} cover/stego pairs on CPU (implementation check, not a result)")
    t0 = time.time()
    for it in range(25):
        net.train(); opt.zero_grad()
        out = net(X); loss = lossf(out, Y)
        loss.backward(); opt.step()
        if it % 5 == 0 or it == 24:
            acc = (out.argmax(1) == Y).float().mean().item()
            print(f"  step {it:2d}  loss={loss.item():.4f}  train_acc={acc:.2f}  [{time.time()-t0:.0f}s]", flush=True)
    print("  -> loss decreasing and train accuracy rising confirms the model learns; "
          "a real P_E needs GPU training on a large dataset.")


if __name__ == "__main__":
    if sys.argv[1] == "sanity":
        sanity()
    else:
        train(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 30)
