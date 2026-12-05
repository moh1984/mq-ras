"""
Initial evaluation of MQ-RDM vs. the OpenStego-style random-LSB baseline,
plus an ablation (no ECC / no PLC).

Dataset (prototype only): 256x256 grayscale crops from the scikit-image
sample images. A publishable evaluation must use BOSSbase / BOWS2 / ALASKA2.

Outputs: results_raw.csv (one row per image x method x channel)
         results_summary.csv / printed table (means per method x channel)
"""
import csv
import io
import os
import sys
import time

import numpy as np
from PIL import Image
from skimage import data, color
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

import mqrdm
import baseline_lsb as lsb

CHANNELS = ["lossless", 50, 60, 65, 70, 75, 80, 85, 90, 95]
MSG_BYTES = 64
OUT = os.path.dirname(os.path.abspath(__file__))


def jpeg(img, q):
    if q == "lossless":
        return img
    b = io.BytesIO()
    Image.fromarray(img).save(b, "JPEG", quality=q)
    b.seek(0)
    return np.array(Image.open(b))


def load_patches(size=256):
    names = ["camera", "astronaut", "coffee", "chelsea", "rocket", "coins", "moon",
             "grass", "gravel", "brick", "hubble_deep_field", "immunohistochemistry",
             "clock", "cat", "retina"]
    patches = []
    for n in names:
        im = getattr(data, n)()
        if im.ndim == 3:
            im = (color.rgb2gray(im[..., :3]) * 255).round().astype(np.uint8)
        h, w = im.shape
        for y in range(0, h - size + 1, size):
            for x in range(0, w - size + 1, size):
                p = im[y:y + size, x:x + size]
                if p.std() > 5:                      # skip flat (e.g. black border) crops
                    patches.append((f"{n}_{y}_{x}", p))
    return patches


METHODS = {
    "LSB (OpenStego-like)": None,
    "DCT-QIM (no PLC, no ECC)": mqrdm.Params(n_iter=0, nsym=0),
    "DCT-QIM + ECC (no PLC)": mqrdm.Params(n_iter=0),
    "DCT-QIM + PLC (no ECC)": mqrdm.Params(nsym=0),
    "MQ-RDM (PLC + ECC)": mqrdm.Params(),
}


def run():
    patches = load_patches()
    print(f"{len(patches)} patches", flush=True)
    rows = []
    t0 = time.time()
    for k, (name, cover) in enumerate(patches):
        rng = np.random.default_rng(k)
        msg = rng.bytes(MSG_BYTES)
        pw = f"key-{k}"
        for mname, p in METHODS.items():
            if p is None:
                st, info = lsb.embed(cover, msg, pw)
                n = info["payload_bits"]
                ref = info["bits"]
                getbits = lambda im: lsb.extract_bits(im, pw, n)
                getmsg = lambda im: lsb.extract(im, pw)
            else:
                st, info = mqrdm.embed(cover, msg, pw, p)
                n = info["payload_bits"]
                ref = info["bits"]                      # the bits we INTENDED to embed
                getbits = lambda im, p=p: mqrdm.extract_bits(im, pw, n, p)
                getmsg = lambda im, p=p: mqrdm.extract(im, pw, p)
            q_psnr = psnr(cover, st, data_range=255)
            q_ssim = ssim(cover, st, data_range=255)
            for ch in CHANNELS:
                r = jpeg(st, ch)
                ber = float((getbits(r) != ref).mean())
                ok = getmsg(r) == msg
                rows.append(dict(image=name, method=mname, channel=ch, psnr=q_psnr, ssim=q_ssim,
                                 bpp=info["bpp"], ber=ber, success=int(ok)))
        if k % 10 == 0:
            print(f"  {k + 1}/{len(patches)}  {time.time() - t0:.0f}s", flush=True)

    with open(os.path.join(OUT, "results_raw.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # summary
    summ = []
    for mname in METHODS:
        mr = [r for r in rows if r["method"] == mname]
        base = dict(method=mname, psnr=np.mean([r["psnr"] for r in mr]),
                    ssim=np.mean([r["ssim"] for r in mr]), bpp=np.mean([r["bpp"] for r in mr]))
        for ch in CHANNELS:
            cr = [r for r in mr if r["channel"] == ch]
            base[f"ber_{ch}"] = np.mean([r["ber"] for r in cr])
            base[f"succ_{ch}"] = 100 * np.mean([r["success"] for r in cr])
        summ.append(base)
    with open(os.path.join(OUT, "results_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)

    print(f"\nimages={len(patches)}  message={MSG_BYTES} bytes  time={time.time() - t0:.0f}s")
    print(f"{'method':28s} {'PSNR':>6s} {'SSIM':>7s} {'bpp':>7s} | success % per channel")
    print(" " * 52 + " ".join(f"{str(c):>8s}" for c in CHANNELS))
    for s in summ:
        print(f"{s['method']:28s} {s['psnr']:6.2f} {s['ssim']:7.4f} {s['bpp']:7.4f} | "
              + " ".join(f"{s[f'succ_{c}']:8.1f}" for c in CHANNELS))
    print("\nraw BER (before ECC)")
    for s in summ:
        print(f"{s['method']:28s} " + " ".join(f"{s[f'ber_{c}']:8.4f}" for c in CHANNELS))


if __name__ == "__main__":
    run()
